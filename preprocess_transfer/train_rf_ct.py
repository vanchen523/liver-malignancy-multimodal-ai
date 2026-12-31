#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""预处理迁移实验（preprocess_transfer）——实测「CRvA 逐折标准化能否迁移到战役神经模型、
天花板会不会动」。

背景纠正（用户 2026-12-21）：rf 族 = 影像/融合/消融**神经模型**（run_campaign.py L102-106），
非随机森林 → 天花板 rf+51-blank 0.8109 是神经模型，预处理**可能**移动天花板，必须实测。

干预（只改这一个）：给各模型 51 维临床特征加 CRvA 的**逐折 StandardScaler + clip±5**
（复刻 rva/train_crva.py L280-296 ScaledDataset：mean/std 仅 fit 该折 inner-train、clip±5、
零 std 保护）→ 无泄漏。

其余完全同战役协议：5 折 StratifiedKFold(split_seed=1988)、inner-train(训练+scaler fit)/
inner-val(仅早停)/outer-val(测试、只预测一次)、FocalLoss(γ=2, 逆频 alpha)、
AdamW(lr=5e-4, wd=1e-2)、CosineAnnealingWarmRestarts(T0=10)、epochs=100、patience=15、
**fp32**（临床特征含 Feature_4≈82933 > fp16 上限，必须 fp32）、有效批 4（micro2×accum2）。

raw 与 scaled **同协议同种子配对** → 隔离标准化效应（ΔAUC）。
硬约束：**不改任何战役代码**（train_rerun.py/dataset.py/model.py/train67.py）——本脚本
import 战役 dataset/model/train67 + 包一层标准化；新文件、marker 幂等、P40(torch2) 不碰。

用法（单 model×scale×seed，跑 5 折 + 合并）：
  python3 preprocess_transfer/train_transfer.py --exp_name rf+51-blank --scale scaled --seed 22 --gpu 0
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold, train_test_split

# ---------------------------------------------------------------- workspace + 战役代码 import
def resolve_workspace():
    for c in [os.environ.get('STUDY_WORKSPACE', ''),
              os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]:
        if os.path.isdir(os.path.join(c, 'rerun')) and os.path.isfile(os.path.join(c, 'train67.py')):
            return c
    raise RuntimeError('workspace not found; set STUDY_WORKSPACE or run from the repository root')


WORKSPACE = resolve_workspace()
PT_DIR = os.path.dirname(os.path.abspath(__file__))          # preprocess_transfer/
if WORKSPACE not in sys.path:
    sys.path.insert(0, WORKSPACE)

# import 战役组件（只读，不改）
from dataset import CT3DDataset                                # noqa: E402
from model import SimpleAxialClassifier, SimClassifier         # noqa: E402
from train67 import FocalLoss, validate, evaluate_model        # noqa: E402  (validate/evaluate 为 fp32)
from train67 import train_epoch as train_epoch_amp             # noqa: E402  (AMP fp16，战役原版 train_epoch)

DATA_ROOT_DEFAULT = os.path.join(os.path.dirname(WORKSPACE), 'ct_data', 'new_dataset')
CACHE_DEFAULT = os.path.join(WORKSPACE, 'cache')
PRETRAINED_DEFAULT = os.path.join(WORKSPACE, 'logs_simclr', 'simclr_pretrain_20260817_160701', 'best_model.pth')
SEEDS = [22, 53, 84, 115, 146]


# ---------------------------------------------------------------- 标准化包装（复刻 ScaledDataset，作用于 'features'）
class ScaledFeatures(torch.utils.data.Dataset):
    """逐折标准化包装：'features'(51 维临床) -> clamp((x-mean)/std, ±clip)。
    mean/std 仅由调用方用该折 inner-train 拟合传入 -> 无泄漏。复刻 train_crva.ScaledDataset。"""

    def __init__(self, base, mean, std, clip=5.0):
        self.base = base
        self.mean = mean            # torch.Tensor[51] (CPU)
        self.std = std              # torch.Tensor[51] (CPU)
        self.clip = clip

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        d = dict(self.base[i])
        d['features'] = torch.clamp((d['features'] - self.mean) / self.std, -self.clip, self.clip)
        return d


# ---------------------------------------------------------------- 快速临床数据集（blank/unused CT → dummy 体积，免逐样本缓存 I/O）
class FastClinicalDataset(torch.utils.data.Dataset):
    """从 CT3DDataset.patient_data 取 (id,label,features)，**不加载 CT 体积**。
    rf+51-blank 的 CT 为 blank、Clinical51 体积不被 SimClassifier 使用 → dummy 零体积等价且快。"""

    def __init__(self, ct_ds, max_slices=512, hw=(128, 128)):
        self.items = [(p['id'], int(p['label']),
                       torch.as_tensor(np.asarray(p['features'], dtype=np.float32)))
                      for p in ct_ds.patient_data]
        self.max_slices = max_slices
        self.hw = hw

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        pid, lab, feat = self.items[i]
        return {'id': pid, 'label': lab, 'features': feat}


def fast_collate(batch):
    feats = torch.stack([b['features'] for b in batch])
    labels = torch.tensor([b['label'] for b in batch], dtype=torch.long)
    ids = [b['id'] for b in batch]
    B = len(batch)
    volume = torch.zeros((B, 1, 512, 128, 128))   # dummy blank CT（等价 blank/unused）
    depths = torch.tensor([512] * B, dtype=torch.long)
    return {'volume': volume, 'features': feats, 'label': labels, 'depth': depths, 'id': ids}


# ---------------------------------------------------------------- CT 输入包装（复刻 train_rerun.CTInputWrapper；本实验 dummy 即 blank，未用）
class CTInputWrapper:
    def __init__(self, loader, mode):
        self.loader = loader
        self.mode = mode

    def __iter__(self):
        for batch in self.loader:
            v = batch['volume']
            if self.mode == 'blank':
                batch = dict(batch); batch['volume'] = torch.zeros_like(v)
            elif self.mode == 'gauss':
                batch = dict(batch); batch['volume'] = (torch.randn_like(v) * 0.25 + 0.5).clamp(0.0, 1.0)
            yield batch

    def __len__(self):
        return len(self.loader)


# ---------------------------------------------------------------- fp32 训练 epoch（micro2×accum2，无 autocast）
def train_epoch_fp32(model, loader, criterion, optimizer, device, accum_steps, is_rf):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    optimizer.zero_grad(set_to_none=True)
    for i, data in enumerate(loader):
        volumes = data['volume'].to(device, non_blocking=True)
        features = data['features'].to(device, non_blocking=True)
        labels = data['label'].to(device, non_blocking=True)
        depths = data['depth'].to(device, non_blocking=True)
        outputs = model(volumes, features, depths) if is_rf else model(features)
        loss = criterion(outputs, labels)
        (loss / accum_steps).backward()
        if (i + 1) % accum_steps == 0 or (i + 1) == len(loader):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        running_loss += loss.item() * volumes.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    if torch.isnan(torch.tensor(running_loss)):
        raise FloatingPointError('train loss NaN（fp32 下不应发生；检查特征/标签）')
    return running_loss / max(total, 1), 100.0 * correct / max(total, 1)


def make_model(args, device):
    """复刻 train_rerun.make_model：rf* => SimpleAxialClassifier(SimCLR 冻结 layer1-2/微调 3-4)；其余 => SimClassifier。"""
    if args.exp_name.startswith('rf'):
        pretrained = args.pretrained_path if args.encoder_init == 'simclr' else None
        model = SimpleAxialClassifier(num_classes=2, in_channels=1,
                                      aux_feature_size=args.aux_feature_size,
                                      pretrained_path=pretrained, freeze_encoder=True)
        if args.encoder_init == 'imagenet':
            for p in model.axial_net.parameters():
                p.requires_grad = False
            for idx in (6, 7):
                for p in model.axial_net[idx].parameters():
                    p.requires_grad = True
    else:
        model = SimClassifier(num_classes=2, aux_feature_size=args.aux_feature_size)
    return model.to(device)


# ---------------------------------------------------------------- 单折（复刻 train_rerun.run_fold + 标准化 + fp32）
def run_fold(args, dataset, labels_arr, folds, fold_idx, device, log_root):
    scale_tag = 'scaled' if args.scale == 'scaled' else 'raw'
    exp = f"{args.exp_name}_{scale_tag}"
    tag = f"{exp}_ss{args.split_seed}_s{args.seed}_f{fold_idx}"
    fold_dir = os.path.join(log_root, tag)
    done = os.path.join(fold_dir, 'DONE')
    if os.path.exists(done):
        print(f'[skip] {tag} 已完成')
        return
    os.makedirs(fold_dir, exist_ok=True)
    t0 = time.time()
    # per-fold RNG（与战役一致）
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tr_idx, va_idx = folds[fold_idx]
    inner_tr, inner_va = train_test_split(tr_idx, test_size=args.inner_val_frac,
                                          stratify=labels_arr[tr_idx], random_state=args.inner_seed)
    # ---- 标准化：仅 fit 该折 inner-train 的 'features'（无泄漏）----
    if args.scale == 'scaled':
        feats = np.stack([np.asarray(dataset.patient_data[i]['features']) for i in inner_tr]).astype(np.float64)
        mean = torch.as_tensor(feats.mean(0), dtype=torch.float32)
        std = torch.as_tensor(feats.std(0), dtype=torch.float32)
        std[std < 1e-8] = 1.0
        base = ScaledFeatures(dataset, mean, std, clip=5.0)
    else:
        base = dataset

    def mk_loader(idxs, shuffle, micro):
        return DataLoader(Subset(base, idxs), batch_size=micro,
                          collate_fn=CT3DDataset.collate_fn, shuffle=shuffle,
                          num_workers=args.num_workers, pin_memory=True)

    train_loader = mk_loader(inner_tr, True, args.micro_batch_size)
    inner_val_loader = mk_loader(inner_va, False, 4)
    outer_val_loader = mk_loader(va_idx, False, 4)
    # blank 对照修复：此前 --ct_input 未接入数据路径（CTInputWrapper 从未实例化）→ blank 实为真实体积。
    # 现在 ct_input=blank 时用 CTInputWrapper 把体积置零：同架构、同深度、仅去掉 CT 内容（干净的空白对照）。
    if args.ct_input == 'blank':
        train_loader = CTInputWrapper(train_loader, 'blank')
        inner_val_loader = CTInputWrapper(inner_val_loader, 'blank')
        outer_val_loader = CTInputWrapper(outer_val_loader, 'blank')

    model = make_model(args, device)
    n_params = sum(p.numel() for p in model.parameters())
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    is_rf = args.exp_name.startswith('rf')

    cnt = Counter(int(labels_arr[i]) for i in inner_tr)
    n_train = len(inner_tr)
    weights = [n_train / cnt.get(c, 1) if cnt.get(c, 0) else 1.0 for c in range(2)]
    class_weights = torch.tensor(weights, dtype=torch.float).to(device)
    criterion = FocalLoss(alpha=class_weights, gamma=2.0)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)

    best_inner_loss, best_epoch, best_state, patience = float('inf'), -1, None, 0
    amp_scaler = torch.amp.GradScaler() if args.amp else None
    for epoch in range(1, args.epochs + 1):
        if args.amp:
            tr_loss, tr_acc = train_epoch_amp(args, model, train_loader, optimizer,
                                              criterion, amp_scaler, device, epoch)
        else:
            tr_loss, tr_acc = train_epoch_fp32(model, train_loader, criterion, optimizer,
                                               device, args.accum_steps, is_rf)
        iv_loss, iv_acc, _, _ = validate(args, model, inner_val_loader, criterion, device)
        scheduler.step()
        if iv_loss < best_inner_loss - 1e-5:
            best_inner_loss, best_epoch = iv_loss, epoch
            best_state = {k: v.detach().to('cpu', copy=True) for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= args.patience:
                print(f'  [{tag}] 早停 @ {epoch}（best {best_epoch}）')
                break
        if epoch % 10 == 0 or epoch == 1:
            print(f'  [{tag}] ep{epoch} train {tr_loss:.4f}/{tr_acc:.1f} inner {iv_loss:.4f}/{iv_acc:.1f} ({time.time()-t0:.0f}s)')

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    # ---- outer-val 仅评估一次（fp32，train67.evaluate_model）----
    results_df, test_labels, test_probs, accuracy, conf, report, cis = \
        evaluate_model(args, model, outer_val_loader, criterion, device)
    results_df.to_csv(os.path.join(fold_dir, 'val_predictions.csv'), index=False)
    from sklearn.metrics import roc_auc_score
    fold_auc = float(roc_auc_score(test_labels, test_probs)) if len(set(test_labels)) > 1 else float('nan')
    cfg = {'exp': exp, 'scale': args.scale, 'seed': args.seed, 'fold': fold_idx,
           'split_seed': args.split_seed, 'inner_seed': args.inner_seed,
           'ct_input': args.ct_input, 'encoder_init': args.encoder_init,
           'n_params': n_params, 'trainable_params': n_train_params,
           'inner_fit_n': len(inner_tr), 'inner_va_n': len(inner_va), 'outer_val_n': len(va_idx),
           'best_epoch': best_epoch, 'best_inner_loss': round(best_inner_loss, 4),
           'outer_auc': round(fold_auc, 4), 'outer_acc': round(accuracy, 2),
           'fp32': not args.amp, 'amp': args.amp, 'micro_batch': args.micro_batch_size, 'accum': args.accum_steps,
           'seconds': round(time.time() - t0, 1),
           'finished_at': datetime.now().isoformat(timespec='seconds')}
    with open(os.path.join(fold_dir, 'run_config.json'), 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1)
    with open(done, 'w') as f:
        f.write(f'best_epoch={best_epoch} fold_auc={fold_auc:.4f} n_val={len(va_idx)}\n')
    print(f'[done] {tag}: fold AUC={fold_auc:.4f} best_ep={best_epoch} n_val={len(va_idx)} ({time.time()-t0:.0f}s)')


# ---------------------------------------------------------------- 合并某种子 5 折 -> merged OOF
def merge_seed_oof(args, log_root):
    scale_tag = 'scaled' if args.scale == 'scaled' else 'raw'
    exp = f"{args.exp_name}_{scale_tag}"
    parts = []
    for f in range(5):
        p = os.path.join(log_root, f'{exp}_ss{args.split_seed}_s{args.seed}_f{f}', 'val_predictions.csv')
        if not os.path.exists(p):
            print(f'[merge] 缺折 {f}'); return
        df = pd.read_csv(p)
        df = df.rename(columns={'ID': 'id', 'True_Label': 'true_label',
                                'Predicted_Label': 'predicted_label', 'Probability': 'probability'})
        parts.append(df[['id', 'true_label', 'predicted_label', 'probability']])
    df = pd.concat(parts, ignore_index=True).drop_duplicates(subset='id', keep='first')
    df['id'] = df['id'].astype(str)
    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score(df['true_label'], df['probability']))
    out = os.path.join(log_root, f'{exp}_ss{args.split_seed}_s{args.seed}_oof.csv')
    df.to_csv(out, index=False, encoding='utf-8-sig')
    print(f'[merge] {exp} seed={args.seed} MERGED OOF AUC={auc:.4f} (n={len(df)}, pos={int(df.true_label.sum())}) -> {out}')
    return auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)          # rf+51-blank / Clinical51
    ap.add_argument('--id_label_csv', default='rerun/data/id_label_51_bin.csv')
    ap.add_argument('--aux_feature_size', type=int, default=51)
    ap.add_argument('--scale', default='scaled', choices=['raw', 'scaled'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--split_seed', type=int, default=1988)
    ap.add_argument('--inner_seed', type=int, default=3407)
    ap.add_argument('--inner_val_frac', type=float, default=0.2)
    ap.add_argument('--ct_input', default='blank', choices=['real', 'blank', 'gauss'])
    ap.add_argument('--encoder_init', default='simclr', choices=['simclr', 'imagenet'])
    ap.add_argument('--pretrained_path', default=PRETRAINED_DEFAULT)
    ap.add_argument('--data_root', default=DATA_ROOT_DEFAULT)
    ap.add_argument('--cache_dir', default=CACHE_DEFAULT)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--weight_decay', type=float, default=1e-2)
    ap.add_argument('--amp', action='store_true',
                    help='fp16 AMP（战役原版 train67.train_epoch + GradScaler）；scaled 后特征 clip±5 无 82932 溢出。默认 fp32')
    ap.add_argument('--micro_batch_size', type=int, default=2)
    ap.add_argument('--accum_steps', type=int, default=2)
    ap.add_argument('--num_workers', type=int, default=2)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--log_root', default=None)
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--merge_only', action='store_true')
    args = ap.parse_args()

    log_root = args.log_root or os.path.join(PT_DIR, 'logs')
    os.makedirs(log_root, exist_ok=True)
    if args.merge_only:
        merge_seed_oof(args, log_root)
        return

    if torch.cuda.is_available() and str(args.gpu).isdigit():
        torch.cuda.set_device(int(args.gpu))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gname = torch.cuda.get_device_name(device) if torch.cuda.is_available() else 'CPU'
    print(f'[transfer] exp={args.exp_name} scale={args.scale} seed={args.seed} gpu={args.gpu}({gname}) '
          f'ct={args.ct_input} init={args.encoder_init} fp32 micro={args.micro_batch_size}x{args.accum_steps}')

    id_csv = args.id_label_csv
    if not os.path.isabs(id_csv):
        for cand in [os.path.join(WORKSPACE, id_csv), os.path.join(WORKSPACE, 'rerun', 'data', os.path.basename(id_csv))]:
            if os.path.exists(cand):
                id_csv = cand; break
    ct_ds = CT3DDataset(root_dir=args.data_root, id_label_csv=id_csv, max_slices=512,
                        cache_dir=args.cache_dir, aux_feature_size=args.aux_feature_size)
    dataset = ct_ds   # 【真CT版】直接用 CT3DDataset（从 cache 加载真实 CT 体积），非 FastClinicalDataset 的 dummy
    labels_arr = np.array([dataset.patient_data[i]['label'] for i in range(len(dataset))])
    print(f'[data] cohort={len(dataset)} pos={int((labels_arr==1).sum())} neg={int((labels_arr==0).sum())} '
          f'分布={Counter(labels_arr.tolist())}')
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.split_seed)
    folds = list(skf.split(np.zeros(len(dataset)), labels_arr))
    for fidx in [int(x) for x in args.folds.split(',')]:
        run_fold(args, dataset, labels_arr, folds, fidx, device, log_root)
    merge_seed_oof(args, log_root)


if __name__ == '__main__':
    main()