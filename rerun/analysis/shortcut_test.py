#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""快捷方式测试（回应 R2-重6：模型到底在学 CT 还是只学病史特征？）。

加载 rf+51 已训练检查点（5 折），在外层验证折上做纯推理（不训练），
共 5 种输入条件：
  A 真实CT + 真实特征        —— 基线
  B 真实CT + 洗牌特征        —— 特征向量整体跨患者置换（固定种子），CT 保留、特征信息破坏
  C 空白CT + 真实特征        —— 仅特征信号
  D 空白CT + 洗牌特征        —— 随机地板
  E 真实CT + 仅洗牌病史特征  —— 只置换 yuanfa（病史）列、其余特征保持真实 →
    直接量化"历史因素单独改变输出的频率"（审稿人点名要求的测试）
ΔAUC(A−B) ≈ CT 贡献；ΔAUC(A−C) ≈ 特征贡献；D 应 ≈ 0.5；
E 的 ΔAUC 与 flip_rate_vs_A 直接回答模型是否走病史特征快捷方式。
若 B ≈ A（洗牌特征不掉点）而 C 明显高 → 模型走特征快捷方式（审稿人担忧成立）；
若 B 明显 < A 且 C ≈ 0.5 → CT 是主要信息源（回应审稿人）。
flip_rate_vs_A = 预测标签相对基线 A 发生改变的患者比例。

检查点处理：主战役默认不落盘检查点；本脚本先在 results/shortcut_ckpt/ 与
战役日志目录查找，缺失时自动按同协议训练（train_rerun.py --save_checkpoints，
种子受控可复现，需要 --gpu，约 10 分钟/折）。当前适配 rf+51（51 维二值化 CSV）；
其他模型请先修改 main() 中数据集构建段与 AUX_* 常量。

默认 CPU 运行（战役占用 GPU 期间）；空闲时可 --gpu N 加速（自动训练必须 GPU）。

输出（rerun/analysis/results/shortcut/）：
  conditions_comparison.csv   各条件 OOF AUC/Accuracy/flip_rate/ΔAUC
  per_fold_detail.csv         逐折明细

用法：python3 rerun/analysis/shortcut_test.py [--exp rf+51] [--seed 22] [--gpu N]
"""
import argparse
import csv as _csv
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score

import common as C
sys.path.insert(0, C.WORKSPACE)

from dataset import CT3DDataset                      # noqa: E402
from model import SimpleAxialClassifier              # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
import torch                                         # noqa: E402
from torch.utils.data import DataLoader, Subset      # noqa: E402

AUX_SIZE = 51                        # rf+51：51 维二值化 CSV
AUX_CSV = 'id_label_51_bin.csv'


def find_checkpoints(args):
    """逐折在候选目录查找检查点（shortcut_ckpt 优先），返回 {fold: path 或 None}。"""
    tag = f"{args.exp}_ss{args.split_seed}_s{args.seed}_t0"
    roots = [os.path.join(C.RESULTS_ROOT, 'shortcut_ckpt'), args.log_root]
    found = {}
    for f in range(5):
        found[f] = None
        for root in roots:
            p = os.path.join(root, f'{tag}_f{f}', 'model_best.pth')
            if os.path.exists(p):
                found[f] = p
                break
    return found


def auto_train_missing(args, found):
    """缺失折自动训练到 results/shortcut_ckpt/（种子受控、可复现）。"""
    missing = [f for f, p in found.items() if p is None]
    if not missing:
        return found
    if not args.auto_train:
        print(f'⚠️ {len(missing)} 折缺检查点；已指定 --no_auto_train，跳过这些折')
        return found
    if args.gpu is None:
        print('❌ 自动训练需要 GPU（--gpu N）；CPU 训练 RF 模型过慢')
        return found
    ckpt_root = os.path.join(C.RESULTS_ROOT, 'shortcut_ckpt')
    os.makedirs(ckpt_root, exist_ok=True)
    cmd = [sys.executable, os.path.join(C.WORKSPACE, 'rerun', 'train_rerun.py'),
           '--exp_name', args.exp,
           '--id_label_csv', os.path.join(C.WORKSPACE, 'rerun', 'data', AUX_CSV),
           '--aux_feature_size', str(AUX_SIZE),
           '--seed', str(args.seed), '--split_seed', str(args.split_seed),
           '--trial', '0',
           '--folds', ','.join(str(f) for f in missing),
           '--save_checkpoints', '--gpu', str(args.gpu),
           '--log_root', ckpt_root]
    print(f'🔄 自动训练 {len(missing)} 折检查点（约 {len(missing) * 10} 分钟 GPU）...')
    rc = subprocess.call(cmd, cwd=C.WORKSPACE)
    if rc != 0:
        print(f'❌ 自动训练失败（返回码 {rc}）')
        return found
    return find_checkpoints(args)


def history_feature_index():
    """病史特征（yuanfa）在特征向量中的下标：特征向量=CSV 第 [2:] 列按序（dataset.py）。"""
    hdr_path = os.path.join(C.WORKSPACE, 'rerun', 'data', AUX_CSV)
    for enc in ('utf-8', 'gbk'):
        try:
            with open(hdr_path, encoding=enc) as f:
                header = next(_csv.reader(f))
            if 'yuanfa' in header:
                return header.index('yuanfa') - 2
            break
        except UnicodeDecodeError:
            continue
    return 0  # 兜底：51 维 CSV 中 yuanfa 为第一特征列


def build_model(checkpoint_path, aux_size, device):
    """加载训练好的完整模型（SimCLR 架构）。"""
    model = SimpleAxialClassifier(num_classes=2, in_channels=1,
                                  aux_feature_size=aux_size,
                                  pretrained_path=None, freeze_encoder=True)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    return model


@torch.no_grad()
def predict_condition(model, dataset, idxs, batch_size, device,
                      ct_mode='real', shuffle_cols=None,
                      feat_matrix=None, feat_perm=None, id_to_pos=None):
    """对给定患者子集按条件前向推理，返回 (labels, probs, ids)。

    shuffle_cols: None=不洗牌；'all'=特征向量整体跨患者置换；
                  列下标列表=仅置换指定列（如仅病史特征）。
    """
    loader = DataLoader(Subset(dataset, idxs), batch_size=batch_size,
                        collate_fn=CT3DDataset.collate_fn, shuffle=False,
                        num_workers=0, pin_memory=False)
    labels, probs, ids_all = [], [], []
    for batch in loader:
        vol = batch['volume']
        if ct_mode == 'blank':
            vol = torch.zeros_like(vol)
        feat = batch['features']
        ids = [str(i) for i in batch['id']]
        ids_all.extend(ids)
        if shuffle_cols is not None:
            pos = np.array([id_to_pos[i] for i in ids])
            if shuffle_cols == 'all':
                feat = torch.tensor(feat_matrix[feat_perm[pos]], dtype=torch.float32)
            else:
                feat = feat.clone()
                for col in shuffle_cols:
                    feat[:, col] = torch.tensor(
                        feat_matrix[feat_perm[pos], col], dtype=torch.float32)
        out = model(vol.to(device), feat.to(device), batch['depth'].to(device))
        prob = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
        probs.append(prob)
        labels.append(batch['label'].cpu().numpy())
    return np.concatenate(labels), np.concatenate(probs), ids_all


def main():
    ap = argparse.ArgumentParser(description='快捷方式测试（特征交换/空白CT推理）')
    ap.add_argument('--exp', default='rf+51')
    ap.add_argument('--seed', type=int, default=22)
    ap.add_argument('--split_seed', type=int, default=1988)
    ap.add_argument('--log_root', default=C.LOG_ROOT)
    ap.add_argument('--gpu', type=str, default=None, help='缺省用 CPU')
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--no_auto_train', action='store_true',
                    help='缺检查点时不自动训练')
    args = ap.parse_args()
    args.auto_train = not args.no_auto_train

    device = torch.device(f'cuda:{args.gpu}' if args.gpu else 'cpu')
    print(f'设备: {device}')

    # 检查点：查找 → 缺失自动训练
    found = auto_train_missing(args, find_checkpoints(args))
    n_found = sum(1 for p in found.values() if p)
    print(f'检查点: {n_found}/5 折可用')
    if n_found == 0:
        print('❌ 无可用检查点，退出')
        return

    # 数据集（aux=51 二值化 CSV）
    dataset = CT3DDataset(
        root_dir=os.path.join(os.path.dirname(C.WORKSPACE), 'ct_data', 'new_dataset'),
        id_label_csv=os.path.join(C.WORKSPACE, 'rerun', 'data', AUX_CSV),
        max_slices=512, cache_dir=os.path.join(C.WORKSPACE, 'cache'),
        aux_feature_size=AUX_SIZE)
    labels_arr = np.array([dataset[i]['label'] for i in range(len(dataset))])
    n = len(dataset)
    print(f'数据集: {n} 例')

    # 特征置换矩阵 + 病史特征列位置（固定种子跨患者洗牌）
    all_pids = [dataset.patient_data[i]['id'] for i in range(len(dataset))]
    id_to_pos = {pid: i for i, pid in enumerate(all_pids)}
    feat_matrix = np.stack([np.asarray(dataset.id_features[pid], dtype=np.float32)
                            for pid in all_pids])
    rng = np.random.default_rng(42)
    feat_perm = rng.permutation(len(all_pids))
    hist_idx = history_feature_index()
    print(f'病史特征 (yuanfa) 特征向量下标: {hist_idx}')

    skf = StratifiedKFold(5, shuffle=True, random_state=args.split_seed)
    folds = list(skf.split(np.zeros(n), labels_arr))

    conditions = {
        'A_realCT_realFeat': dict(ct_mode='real', shuffle_cols=None),
        'B_realCT_shuffledFeat': dict(ct_mode='real', shuffle_cols='all'),
        'C_blankCT_realFeat': dict(ct_mode='blank', shuffle_cols=None),
        'D_blankCT_shuffledFeat': dict(ct_mode='blank', shuffle_cols='all'),
        'E_realCT_shuffledHistory': dict(ct_mode='real', shuffle_cols=[hist_idx]),
    }
    cond_records = {k: {'labels': [], 'probs': [], 'ids': []} for k in conditions}
    fold_records = []

    for fold_idx in range(5):
        ckpt = found.get(fold_idx)
        if not ckpt:
            print(f'⚠️ 缺少检查点，跳过 fold {fold_idx}')
            continue
        tr_idx, va_idx = folds[fold_idx]
        model = build_model(ckpt, aux_size=AUX_SIZE, device=device)
        for cname, ckwargs in conditions.items():
            lab, prob, ids = predict_condition(
                model, dataset, va_idx, args.batch_size, device,
                ct_mode=ckwargs['ct_mode'], shuffle_cols=ckwargs['shuffle_cols'],
                feat_matrix=feat_matrix, feat_perm=feat_perm, id_to_pos=id_to_pos)
            cond_records[cname]['labels'].append(lab)
            cond_records[cname]['probs'].append(prob)
            cond_records[cname]['ids'].extend(ids)
            fold_records.append({
                'fold': fold_idx, 'condition': cname, 'n': len(lab),
                'AUC': roc_auc_score(lab, prob) if len(np.unique(lab)) > 1 else np.nan,
                'Accuracy': accuracy_score(lab, (prob >= 0.5).astype(int)),
            })
        print(f'fold {fold_idx} 完成（5 条件）')
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_dir = os.path.join(C.RESULTS_ROOT, 'shortcut')
    os.makedirs(out_dir, exist_ok=True)

    # 汇总（跨折合并 OOF）+ 翻转率
    oof = {}
    rows = []
    for cname, rec in cond_records.items():
        if not rec['labels']:
            continue
        lab = np.concatenate(rec['labels'])
        prob = np.concatenate(rec['probs'])
        oof[cname] = {i: int(p >= 0.5) for i, p in zip(rec['ids'], prob)}
        rows.append({
            'condition': cname, 'n_oof': len(lab),
            'AUC': roc_auc_score(lab, prob),
            'Accuracy': accuracy_score(lab, (prob >= 0.5).astype(int)),
        })
    comp = pd.DataFrame(rows)
    base_pred = oof.get('A_realCT_realFeat', {})
    for cname, rec in oof.items():
        if cname == 'A_realCT_realFeat':
            comp.loc[comp['condition'] == cname, 'flip_rate_vs_A'] = 0.0
        elif base_pred:
            common_ids = set(base_pred) & set(rec)
            flip = (np.mean([base_pred[i] != rec[i] for i in common_ids])
                    if common_ids else np.nan)
            comp.loc[comp['condition'] == cname, 'flip_rate_vs_A'] = flip
    auc_by = {r['condition']: r['AUC'] for r in rows}
    if 'A_realCT_realFeat' in auc_by:
        base = auc_by['A_realCT_realFeat']
        for k in auc_by:
            if k != 'A_realCT_realFeat':
                comp.loc[comp['condition'] == k, 'delta_AUC_vs_A'] = auc_by[k] - base
    comp.to_csv(os.path.join(out_dir, 'conditions_comparison.csv'),
                index=False, encoding='utf-8-sig')
    pd.DataFrame(fold_records).to_csv(os.path.join(out_dir, 'per_fold_detail.csv'),
                                      index=False, encoding='utf-8-sig')

    print('\n=== 快捷方式测试结果（OOF 合并）===')
    print(comp.round(4).to_string(index=False))
    print(f'\n✅ 结果已保存至: {out_dir}')
    print('解读: B≈A 且 C≫地板 → 特征快捷方式; B≪A 且 C≈地板 → CT 主导;')
    print('      E 的 flip_rate = 仅洗牌病史特征时输出改变的患者比例（审稿人要求的频率）')


if __name__ == '__main__':
    main()