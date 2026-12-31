#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
重跑训练脚本 —— 修复审稿人 R2-主要问题2 / R1-2 指出的早停检查点选择泄漏，
并支持重复交叉验证（R2-重3 / R1-3）、空白CT消融（R2-重5）、ImageNet初始化对照（R1-6）。

核心修改（相对 train67.py）：
  1. 【泄漏修复】每个外层训练折内部再分层抽取 --inner_val_frac（默认20%）作为
     内部验证集，早停与最佳检查点选择只使用内部验证折；外层评估折仅用于最终
     OOF 预测，其标签不参与任何模型选择。
  2. --split_seed：五折划分种子。默认 1988（legacy 固定划分）；重复CV时遍历
     20 个不同划分种子，估计患者/分区层面变异性。
  3. --ct_input blank|gauss：CT 分支输入替换（空白零体积 / 高斯噪声），
     辅助向量、融合方式、BiGRU、分类头均保持不变（架构匹配消融）。
  4. --encoder_init imagenet：CT 编码器改用标准 ImageNet 初始化
     （model.py 的 _create_resnet 路径），并套用与 SimCLR 版完全相同的冻结方案
     （冻结 conv1–layer2，微调 layer3/layer4）。
  5. 病史特征二值化：使用 rerun/data/id_label_5{1,6}_bin.csv（yuanfa→0/1）。

复用 train67.py 的 FocalLoss / train_epoch / validate / evaluate_model / 绘图函数，
保证损失、优化器、指标口径与 legacy 实验完全一致。
本脚本不修改工作区任何现有文件。

用法示例（单折冒烟）：
  python3 rerun/train_rerun.py --exp_name rf+51 --id_label_csv rerun/data/id_label_51_bin.csv \
      --aux_feature_size 51 --seed 22 --split_seed 1988 --folds 0 --epochs 2 --patience 999 \
      --gpu 0 --log_root rerun/logs_smoke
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
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold, train_test_split


# --------------------------------------------------------------------------
# 路径解析：STUDY_WORKSPACE 环境变量优先，否则按脚本位置向上解析仓库根
# --------------------------------------------------------------------------
def resolve_workspace():
    candidates = [
        os.environ.get('STUDY_WORKSPACE', ''),
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ]
    for c in candidates:
        if (os.path.isdir(os.path.join(c, 'rerun'))
                and os.path.isfile(os.path.join(c, 'train67.py'))):
            return c
    raise RuntimeError('workspace not found; set STUDY_WORKSPACE or run from the repository root')


WORKSPACE = resolve_workspace()
if WORKSPACE not in sys.path:
    sys.path.insert(0, WORKSPACE)

from dataset import CT3DDataset                      # noqa: E402
from model import SimpleAxialClassifier, SimClassifier  # noqa: E402
try:  # 兼容 upload 包中 train67.py 改名为 train.py 的情形
    from train67 import (train_epoch, validate, evaluate_model,  # noqa: E402
                         FocalLoss, plot_roc_curve, plot_calibration_curve,
                         plot_decision_curve, plot_training_curves)
except ImportError:  # noqa: E402
    from train import (train_epoch, validate, evaluate_model,
                       FocalLoss, plot_roc_curve, plot_calibration_curve,
                       plot_decision_curve, plot_training_curves)


def parse_arguments():
    p = argparse.ArgumentParser(description='重跑训练（内部验证折修复 + 重复CV + 消融支持）')
    # 数据
    p.add_argument('--data_root', type=str, default=None,
                   help='CT DICOM 根目录（默认自动解析 ct_data/new_dataset）')
    p.add_argument('--cache_dir', type=str, default=None,
                   help='体积缓存目录（默认 工作区/cache）')
    p.add_argument('--id_label_csv', type=str, required=True)
    p.add_argument('--aux_feature_size', type=int, required=True)
    p.add_argument('--max_slices', type=int, default=512)
    # 模型与训练（默认值与 legacy train67.py 一致）
    p.add_argument('--exp_name', type=str, required=True,
                   help='以 rf 开头 => SimpleAxialClassifier；否则 SimClassifier')
    p.add_argument('--num_classes', type=int, default=2)
    p.add_argument('--in_channels', type=int, default=1)
    p.add_argument('--feature_dim', type=int, default=128)
    p.add_argument('--hidden_size', type=int, default=64)
    p.add_argument('--pretrained_path', type=str, default=None,
                   help='SimCLR 预训练权重（encoder_init=simclr 时使用）')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--weight_decay', type=float, default=1e-2)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--num_workers', type=int, default=8)
    # 实验设计
    p.add_argument('--seed', type=int, required=True, help='训练随机种子')
    p.add_argument('--split_seed', type=int, default=1988, help='五折划分种子')
    p.add_argument('--trial', type=int, default=0)
    p.add_argument('--inner_val_frac', type=float, default=0.2,
                   help='训练折内部验证集比例（用于早停/检查点选择）')
    p.add_argument('--inner_seed', type=int, default=3407,
                   help='内部验证划分种子（所有实验固定，保证可比）')
    p.add_argument('--ct_input', type=str, default='real',
                   choices=['real', 'blank', 'gauss'])
    p.add_argument('--encoder_init', type=str, default='simclr',
                   choices=['simclr', 'imagenet'])
    # 运行环境
    p.add_argument('--gpu', type=str, default='0')
    p.add_argument('--log_root', type=str, default=None)
    p.add_argument('--folds', type=str, default='0,1,2,3,4')
    p.add_argument('--save_checkpoints', action='store_true',
                   help='将最佳权重落盘 model_best.pth（仅 shortcut 测试等少数任务需要；默认只存内存，不写磁盘）')
    return p.parse_args()


def resolve_defaults(args):
    if args.data_root is None:
        args.data_root = os.path.join(os.path.dirname(WORKSPACE),
                                      'ct_data', 'new_dataset')
    if args.cache_dir is None:
        args.cache_dir = os.path.join(WORKSPACE, 'cache')
    if args.log_root is None:
        args.log_root = os.path.join(WORKSPACE, 'rerun', 'logs')
    if args.pretrained_path is None:
        args.pretrained_path = os.path.join(
            WORKSPACE, 'logs_simclr', 'simclr_pretrain_20260817_160701',
            'best_model.pth')
    # id_label_csv 解析：绝对路径 > 工作区相对 > rerun/data 相对
    if not os.path.isabs(args.id_label_csv):
        cand1 = os.path.join(WORKSPACE, args.id_label_csv)
        cand2 = os.path.join(WORKSPACE, 'rerun', 'data',
                             os.path.basename(args.id_label_csv))
        if os.path.exists(cand1):
            args.id_label_csv = cand1
        elif os.path.exists(cand2):
            args.id_label_csv = cand2
        # 否则保持原样，交给 dataset 报错
    return args


class CTInputWrapper:
    """包装 DataLoader，按模式替换 CT 体积输入（架构匹配消融用）。

    real : 原始体积
    blank: 全零（空白）体积
    gauss: 高斯噪声（均值0.5、标准差0.25，截断到[0,1]，匹配归一化体积尺度）
    """

    def __init__(self, loader, mode):
        self.loader = loader
        self.mode = mode

    def __iter__(self):
        for batch in self.loader:
            v = batch['volume']
            if self.mode == 'blank':
                batch = dict(batch)
                batch['volume'] = torch.zeros_like(v)
            elif self.mode == 'gauss':
                batch = dict(batch)
                batch['volume'] = (torch.randn_like(v) * 0.25 + 0.5).clamp(0.0, 1.0)
            yield batch

    def __len__(self):
        return len(self.loader)


def make_model(args, device):
    """模型工厂：rf* => SimpleAxialClassifier；其余 => SimClassifier。"""
    if args.exp_name.startswith('rf'):
        pretrained = args.pretrained_path if args.encoder_init == 'simclr' else None
        model = SimpleAxialClassifier(
            num_classes=args.num_classes,
            in_channels=args.in_channels,
            aux_feature_size=args.aux_feature_size,
            pretrained_path=pretrained,
            freeze_encoder=True,
        )
        if args.encoder_init == 'imagenet':
            # SimpleAxialClassifier(pretrained_path=None) 内部走 _create_resnet：
            # ImageNet 权重 + conv1 单通道适配（RGB均值）。
            # 此处套用与 SimCLR 版相同的冻结方案：冻结全部，再放开 layer3/layer4。
            for param in model.axial_net.parameters():
                param.requires_grad = False
            for idx in (6, 7):  # nn.Sequential: [conv(0),bn1,relu,maxpool,layer1(4),layer2(5),layer3(6),layer4(7)]
                for param in model.axial_net[idx].parameters():
                    param.requires_grad = True
            print('ImageNet 初始化：冻结 conv1–layer2，微调 layer3/layer4（与 SimCLR 版一致）')
    else:
        model = SimClassifier(num_classes=args.num_classes,
                              aux_feature_size=args.aux_feature_size)
    return model.to(device)


def run_fold(args, dataset, labels_arr, folds, fold_idx, device, log_root):
    """训练单个外层折：内部验证折做早停/检查点，外层折只做最终 OOF 评估。"""
    fold_dir = os.path.join(
        log_root,
        f"{args.exp_name}_ss{args.split_seed}_s{args.seed}_t{args.trial}_f{fold_idx}")
    done_marker = os.path.join(fold_dir, 'DONE')
    if os.path.exists(done_marker):
        print(f"[跳过] {fold_dir} 已完成")
        return True
    os.makedirs(fold_dir, exist_ok=True)

    # 全局 RNG 种子（与 legacy train67.py L91-95 一致）：模型初始化、DataLoader
    # shuffle、dropout 均由 (seed, split_seed) 决定，结果可复现；每折独立重设，
    # 断点续跑时单折结果与完整运行一致。
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # ---- 划分：外层折 -> 内部训练/验证 ----
    tr_idx, va_idx = folds[fold_idx]
    inner_tr, inner_va = train_test_split(
        tr_idx,
        test_size=args.inner_val_frac,
        stratify=labels_arr[tr_idx],
        random_state=args.inner_seed,
    )
    print(f"[Fold {fold_idx}] 外层: train={len(tr_idx)}, eval={len(va_idx)} | "
          f"内部: fit={len(inner_tr)}, earlystop={len(inner_va)}")

    def mk_loader(idxs, shuffle):
        return DataLoader(
            Subset(dataset, idxs),
            batch_size=args.batch_size,
            collate_fn=CT3DDataset.collate_fn,
            shuffle=shuffle,
            num_workers=args.num_workers,
            pin_memory=True,
        )

    wrap = lambda l: CTInputWrapper(l, args.ct_input)  # noqa: E731
    train_loader = wrap(mk_loader(inner_tr, True))
    inner_val_loader = wrap(mk_loader(inner_va, False))
    outer_val_loader = wrap(mk_loader(va_idx, False))

    # ---- 模型 / 损失 / 优化器（与 legacy 一致）----
    model = make_model(args, device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    cnt = Counter(int(labels_arr[i]) for i in inner_tr)
    n_train = len(inner_tr)
    weights = [n_train / cnt.get(c, 1) if cnt.get(c, 0) else 1.0
               for c in range(args.num_classes)]
    class_weights = torch.tensor(weights, dtype=torch.float).to(device)
    criterion = FocalLoss(alpha=class_weights, gamma=2.0)

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    scaler = torch.amp.GradScaler()

    # ---- 训练循环：早停与最佳权重只依赖内部验证折 ----
    # 最佳权重以内存 CPU 副本保存（不写磁盘）：所有下游分析只用
    # val_predictions.csv；模型权重仅 shortcut 测试需要，其所需的
    # rf+51 s22 t0 检查点已单独保存。
    best_inner_loss = float('inf')
    best_epoch = -1
    best_inner_acc = float('nan')
    best_state = None
    patience_counter = 0
    train_losses, inner_losses, train_accs, inner_accs = [], [], [], []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(
            args, model, train_loader, optimizer, criterion, scaler, device, epoch)
        inner_loss, inner_acc, _, _ = validate(
            args, model, inner_val_loader, criterion, device)
        scheduler.step()

        train_losses.append(train_loss)
        inner_losses.append(inner_loss)
        train_accs.append(train_acc)
        inner_accs.append(inner_acc)

        if inner_loss < best_inner_loss:
            best_inner_loss = inner_loss
            best_epoch = epoch
            best_inner_acc = inner_acc
            patience_counter = 0
            # 内存 CPU 副本（同一时刻仅一份，RF 约 97MB；旧副本自动释放）
            best_state = {k: v.detach().to('cpu', copy=True)
                          for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"内部验证 loss 在 {args.patience} 轮内未下降，早停于 epoch {epoch}")
                break

    fold_seconds = time.time() - t0
    epochs_run = len(train_losses)

    # ---- 加载最佳权重（内存），仅在外层评估折上生成 OOF 预测 ----
    if best_state is None:  # 首轮即 loss 异常等极端情况的兜底
        print('⚠️ 未记录到最佳权重（loss 异常？），用当前权重评估')
    else:
        model.load_state_dict(best_state)
    if args.save_checkpoints and best_state is not None:
        ckpt_path = os.path.join(fold_dir, 'model_best.pth')
        torch.save({'model_state_dict': best_state,
                    'epoch': best_epoch, 'inner_loss': best_inner_loss,
                    'inner_acc': best_inner_acc,
                    'exp_name': args.exp_name, 'fold': fold_idx,
                    'seed': args.seed, 'split_seed': args.split_seed},
                   ckpt_path)
        print(f'💾 检查点已保存: {ckpt_path}')
    del best_state

    results_df, test_labels, test_probs, accuracy, conf_matrix, class_report, cis = \
        evaluate_model(args, model, outer_val_loader, criterion, device)
    results_df.to_csv(os.path.join(fold_dir, 'val_predictions.csv'), index=False)
    plot_roc_curve(test_labels, test_probs,
                   os.path.join(fold_dir, 'val_roc_curve.png'))
    plot_calibration_curve(test_labels, test_probs,
                           os.path.join(fold_dir, 'val_calibration_curve.png'))
    plot_decision_curve(test_labels, test_probs,
                        os.path.join(fold_dir, 'val_decision_curve.png'))
    plot_training_curves(train_losses, inner_losses, train_accs, inner_accs, fold_dir)

    # 外部折 AUC
    from sklearn.metrics import roc_auc_score, roc_curve, auc as sk_auc
    fpr, tpr, _ = roc_curve(test_labels, test_probs)
    outer_auc = sk_auc(fpr, tpr)

    # ---- 评估报告 ----
    report_lines = [
        f"Exp: {args.exp_name}",
        f"Seed: {args.seed}  SplitSeed: {args.split_seed}  Trial: {args.trial}  Fold: {fold_idx}",
        f"CT input: {args.ct_input}  Encoder init: {args.encoder_init}",
        f"CSV: {os.path.basename(args.id_label_csv)}  aux_dim: {args.aux_feature_size}",
        f"Inner split: fit={len(inner_tr)}, earlystop={len(inner_va)} (frac={args.inner_val_frac}, seed={args.inner_seed})",
        f"Outer eval fold: n={len(va_idx)}",
        f"Epochs run: {epochs_run}  Best epoch (inner val loss): {best_epoch}",
        f"Best inner val loss: {best_inner_loss:.4f}  acc: {best_inner_acc:.2f}%",
        f"Outer fold accuracy: {accuracy:.2f}%",
        f"Outer fold ROC AUC: {outer_auc:.4f}",
        "Confusion Matrix:",
        str(conf_matrix),
        "",
        "置信区间 (95% CI):",
    ]
    for metric, data in cis.items():
        value = round(data['value'] * 100, 2)
        ci_low = round(data['ci'][0] * 100, 2)
        ci_high = round(data['ci'][1] * 100, 2)
        report_lines.append(f"{metric:<12} {value}%  [{ci_low}% - {ci_high}%]")
    with open(os.path.join(fold_dir, 'val_evaluation_report.txt'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(report_lines))

    # ---- run_config.json（完整可复现记录）----
    peak_mem_gb = (torch.cuda.max_memory_allocated(device) / 1e9
                   if torch.cuda.is_available() else 0.0)
    config = {
        'exp_name': args.exp_name,
        'seed': args.seed,
        'split_seed': args.split_seed,
        'trial': args.trial,
        'fold_idx': fold_idx,
        'ct_input': args.ct_input,
        'encoder_init': args.encoder_init,
        'id_label_csv': args.id_label_csv,
        'aux_feature_size': args.aux_feature_size,
        'inner_val_frac': args.inner_val_frac,
        'inner_seed': args.inner_seed,
        'inner_fit_n': len(inner_tr),
        'inner_earlystop_n': len(inner_va),
        'outer_eval_n': len(va_idx),
        'epochs': args.epochs,
        'epochs_run': epochs_run,
        'patience': args.patience,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'batch_size': args.batch_size,
        'max_slices': args.max_slices,
        'best_epoch_inner': best_epoch,
        'best_inner_val_loss': best_inner_loss,
        'outer_accuracy': accuracy,
        'outer_auc': outer_auc,
        'total_params': total_params,
        'trainable_params': trainable_params,
        'fold_seconds': round(fold_seconds, 1),
        'peak_mem_gb': round(peak_mem_gb, 2),
        'gpu': args.gpu,
        'torch_version': torch.__version__,
        'finished_at': datetime.now().isoformat(timespec='seconds'),
    }
    with open(os.path.join(fold_dir, 'run_config.json'), 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    # 机器可读汇总（供冒烟测试/runner 解析）
    print('FOLD_SUMMARY ' + json.dumps({
        'exp_name': args.exp_name, 'fold': fold_idx,
        'epochs_run': epochs_run, 'fold_seconds': round(fold_seconds, 1),
        'peak_mem_gb': config['peak_mem_gb'], 'outer_n': len(va_idx),
        'inner_n': len(inner_va), 'outer_auc': round(outer_auc, 4),
        'best_epoch': best_epoch,
    }))

    with open(done_marker, 'w') as f:
        f.write(datetime.now().isoformat())

    return True


def main():
    args = resolve_defaults(parse_arguments())

    # GPU 设置（物理编号，与 legacy 一致）
    if torch.cuda.is_available() and str(args.gpu).isdigit():
        torch.cuda.set_device(int(args.gpu))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_name = torch.cuda.get_device_name(device) if torch.cuda.is_available() else 'CPU'
    print(f"设备: {device} ({gpu_name})")

    # 数据集与划分（划分只依赖 split_seed，与训练种子无关）
    dataset = CT3DDataset(
        root_dir=args.data_root,
        id_label_csv=args.id_label_csv,
        max_slices=args.max_slices,
        cache_dir=args.cache_dir,
        aux_feature_size=args.aux_feature_size,
    )
    labels_arr = np.array([dataset[i]['label'] for i in range(len(dataset))])
    print(f"数据集: {len(dataset)} 例, 类别分布: {Counter(labels_arr.tolist())}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.split_seed)
    folds = list(skf.split(np.zeros(len(dataset)), labels_arr))

    os.makedirs(args.log_root, exist_ok=True)
    fold_list = [int(x) for x in args.folds.split(',')]
    for fold_idx in fold_list:
        run_fold(args, dataset, labels_arr, folds, fold_idx, device, args.log_root)

    # 任务级完成标记（仅当全部请求的折都完成）
    markers_dir = os.path.join(args.log_root, '.markers')
    os.makedirs(markers_dir, exist_ok=True)
    all_ok = all(os.path.exists(os.path.join(
        args.log_root,
        f"{args.exp_name}_ss{args.split_seed}_s{args.seed}_t{args.trial}_f{f}", 'DONE'))
        for f in range(5))
    if all_ok:
        marker = os.path.join(
            markers_dir,
            f"{args.exp_name}__ss{args.split_seed}__s{args.seed}__t{args.trial}.done")
        with open(marker, 'w') as f:
            f.write(datetime.now().isoformat())
        print(f"任务完成标记: {marker}")
    else:
        print(f"注意: 仅完成了折 {fold_list}，未写任务级标记")


if __name__ == '__main__':
    main()