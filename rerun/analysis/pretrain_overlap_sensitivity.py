#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R2-其4 预训练重叠敏感性分析（修正版）。

背景：原 aggregate_results.py 的 pretrain_overlap_sensitivity 用
id_label_unlabeled.csv ∩ id_label_55.csv 算重叠 = 0（空交集），未真正排除任何患者，
导致 pretrain_overlap_sensitivity.csv 里 n_overlap_excluded=0、ΔAUC=0.0（平凡结果）。

真实重叠口径：评估队列 cache/(229) ∩ SimCLR 预训练缓存 cache_simclr/(950) = 9 例
（9 例患者 ID 不随仓库分发，见私有数据字典；脚本运行时从缓存目录实时计算重叠名单）。

重要前提（已核实 dataset.py L81）：预训练 CT3DDataset 按 id_label_csv 过滤患者，
而预训练用 id_label_unlabeled.csv(941, 不含任何评估患者)，故这 9 例在预训练扫描
dataset1030 时被滤除、并未进入 SimCLR 训练（cache_simclr 里那 9 个 .npy 是"孤儿缓存"，
由更大的 dataset1030 扫描生成但训练未使用）。即**不存在真实的预训练-评估泄漏**。

本分析仍排除这 9 例重算各模型逐种子 OOF AUC，作为"结论不依赖重叠患者"的定量佐证
（即便保守地按"缓存里出现过"口径排除）。
"""
import os, sys, glob
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# workspace = 仓库根（STUDY_WORKSPACE 环境变量，或按脚本位置向上两级）
SCRIPT = os.path.abspath(__file__)
WS = os.environ.get('STUDY_WORKSPACE') or os.path.dirname(os.path.dirname(SCRIPT))
sys.path.insert(0, os.path.join(WS, 'rerun', 'analysis'))
import common as C

# ---- 真重叠：评估 cache/ ∩ 预训练缓存 cache_simclr/ ----
eval_ids = set(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(WS, 'cache', '*.npy')))
simclr_ids = set(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(WS, 'cache_simclr', '*.npy')))
overlap = sorted(eval_ids & simclr_ids)
print(f"真重叠（评估 cache ∩ 预训练缓存 cache_simclr）: {len(overlap)} 例")
print(f"  {overlap}")
print(f"（评估队列 {len(eval_ids)} 例；预训练缓存 {len(simclr_ids)} 例）\n")

# ---- 加载主战役 OOF ----
data = C.load_master(C.LOG_ROOT)
main = data[data['campaign'] == 'main']
print(f"主战役 OOF 记录: {len(main)} 行, 模型数: {main['exp_name'].nunique()}\n")

rows = []
for exp, grp in main.groupby('exp_name'):
    full, excl = [], []
    for _, gseed in grp.groupby('seed'):
        gseed = gseed.drop_duplicates('ID', keep='first')
        y, p = gseed['True_Label'].values, gseed['Probability'].values
        if len(np.unique(y)) > 1:
            full.append(roc_auc_score(y, p))
        gx = gseed[~gseed['ID'].isin(overlap)]
        yx, px = gx['True_Label'].values, gx['Probability'].values
        if len(np.unique(yx)) > 1:
            excl.append(roc_auc_score(yx, px))
    rows.append({
        'exp_name': exp,
        'n_seeds': len(full),
        'n_overlap_excluded': len(overlap),
        'auc_full': float(np.mean(full)) if full else np.nan,
        'auc_excl_overlap': float(np.mean(excl)) if excl else np.nan,
        'delta_auc': (float(np.mean(excl)) - float(np.mean(full))) if full and excl else np.nan,
    })

df = pd.DataFrame(rows).sort_values('exp_name')
out = os.path.join(WS, 'rerun', 'analysis', 'results', 'main',
                   'pretrain_overlap_sensitivity_corrected.csv')
df.to_csv(out, index=False, encoding='utf-8-sig')
print(f"✅ 已保存: {out}\n")
print(df.to_string(index=False))
print(f"\n解读：delta_auc = 排除 9 例重叠后 − 全量。因这 9 例并未被预训练使用"
      f"（dataset.py L81 按 941 CSV 滤除），ΔAUC 应≈0（仅样本量微扰），"
      f"佐证结论不依赖重叠患者、且无真实泄漏。")