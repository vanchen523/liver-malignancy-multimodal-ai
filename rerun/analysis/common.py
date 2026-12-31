#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重跑分析共享工具：扫描 rerun/logs、构建主预测表、复用 yazu4 方法学。

设计原则：
  - 指标口径/CI方法/亚组定义 全部复用工作区根目录 yazu4.py（legacy 汇总的参考实现），
    保证重跑数字与 legacy 严格可比；
  - 只读扫描，不修改任何现有文件；输出全部写入 rerun/analysis/results/。
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- 路径解析
def resolve_workspace():
    candidates = [
        os.environ.get('STUDY_WORKSPACE', ''),
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    ]
    for c in candidates:
        if (os.path.isdir(os.path.join(c, 'rerun'))
                and os.path.isfile(os.path.join(c, 'train67.py'))):
            return c
    raise RuntimeError('workspace not found; set STUDY_WORKSPACE or run from the repository root')


WORKSPACE = resolve_workspace()
if WORKSPACE not in sys.path:
    sys.path.insert(0, WORKSPACE)
_RERUN_DIR = os.path.join(WORKSPACE, 'rerun')
if _RERUN_DIR not in sys.path:
    sys.path.insert(0, _RERUN_DIR)

import yazu4          # noqa: E402  legacy 方法学（compute_metrics/亚组列表/聚合/绘图）
import run_campaign   # noqa: E402  战役定义（MAIN_MODELS/REPEAT_MODELS/种子）

LOG_ROOT = os.path.join(WORKSPACE, 'rerun', 'logs')
RESULTS_ROOT = os.path.join(WORKSPACE, 'rerun', 'analysis', 'results')

MAIN_SEEDS = run_campaign.MAIN_SEEDS
REPEAT_SEED = run_campaign.REPEAT_SEED
REPEAT_SPLIT_SEEDS = run_campaign.REPEAT_SPLIT_SEEDS

# 重跑模型名 -> legacy 模型名映射（legacy 用 Readfilms 前缀）
NAME_MAP_TO_LEGACY = {
    'rf': 'Readfilms', 'rf+5': 'Readfilms+5', 'rf+51': 'Readfilms+51',
    'rf+55': 'Readfilms+55', 'rf+56': 'Readfilms+56',
    'Clinical5': 'Clinical5', 'Clinical51': 'Clinical51',
    'Clinical55': 'Clinical55', 'Clinical56': 'Clinical56',
}

FOLD_DIR_RE = re.compile(r'^(.+)_ss(\d+)_s(\d+)_t(\d+)_f(\d+)$')


def infer_campaign(split_seed, seed):
    """区分主重跑与重复CV：repeatcv 用 2001-2019 划分 或 (1988, seed=2026)。"""
    if split_seed in REPEAT_SPLIT_SEEDS[1:] or (split_seed == 1988 and seed == REPEAT_SEED):
        return 'repeatcv'
    return 'main'


def scan_fold_dirs(log_root=LOG_ROOT):
    """扫描所有已完成折目录（含 val_predictions.csv），返回 [(meta, pred_path), ...]。"""
    folds = []
    if not os.path.isdir(log_root):
        return folds
    for name in sorted(os.listdir(log_root)):
        d = os.path.join(log_root, name)
        if not os.path.isdir(d):
            continue
        m = FOLD_DIR_RE.match(name)
        pred = os.path.join(d, 'val_predictions.csv')
        if not m or not os.path.exists(pred):
            continue
        cfg = {}
        cfg_path = os.path.join(d, 'run_config.json')
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, encoding='utf-8') as f:
                    cfg = json.load(f)
            except Exception:  # noqa: BLE001
                cfg = {}
        meta = {
            'exp_name': cfg.get('exp_name', m.group(1)),
            'split_seed': int(cfg.get('split_seed', m.group(2))),
            'seed': int(cfg.get('seed', m.group(3))),
            'trial': int(cfg.get('trial', m.group(4))),
            'fold': int(cfg.get('fold_idx', m.group(5))),
            'ct_input': cfg.get('ct_input', 'real'),
            'encoder_init': cfg.get('encoder_init', 'simclr'),
        }
        meta['campaign'] = infer_campaign(meta['split_seed'], meta['seed'])
        folds.append((meta, pred))
    return folds


def load_master(log_root=LOG_ROOT):
    """主预测表：每折每患者一行，含 campaign/亚组标签。空数据返回空 DataFrame。"""
    records = []
    for meta, pred in scan_fold_dirs(log_root):
        df = pd.read_csv(pred)
        rename = {'id': 'ID', 'true_label': 'True_Label',
                  'predicted_label': 'Predicted_Label', 'probability': 'Probability'}
        df.rename(columns={k: v for k, v in rename.items() if k in df.columns}, inplace=True)
        for col in ['True_Label', 'Predicted_Label', 'Probability']:
            if col in df.columns:
                df[col] = pd.to_numeric(
                    df[col].astype(str).str.lstrip("'").str.strip(), errors='coerce')
        df['ID'] = df['ID'].astype(str)
        records.append(df.assign(**meta))
    if not records:
        return pd.DataFrame()
    data = pd.concat(records, ignore_index=True)
    # 亚组标签：复用 yazu4 硬编码列表（= 论文口径）
    data['Subgroup'] = 'Other'
    data.loc[data['ID'].isin(yazu4.GROUP_A), 'Subgroup'] = 'A (无史原发)'
    data.loc[data['ID'].isin(yazu4.GROUP_B), 'Subgroup'] = 'B (有史原发)'
    data.loc[data['ID'].isin(yazu4.GROUP_C), 'Subgroup'] = 'C (无史转移)'
    data.loc[data['ID'].isin(yazu4.GROUP_D), 'Subgroup'] = 'D (有史转移)'
    return data


def per_seed_summary(data, campaign=None):
    """按 (exp_name, seed) 合并 5 折 → 每种子 OOF 指标宽表（yazu4 同构）。

    campaign='repeatcv' 时按 (exp_name, split_seed) 分组，宽表 seed 列填 split_seed。
    返回列: exp_name, seed, AUC, Accuracy, Sensitivity, Specificity, Precision, F1, A, B, C, D
    """
    if data.empty:
        return pd.DataFrame()
    d = data if campaign is None else data[data['campaign'] == campaign]
    if d.empty:
        return pd.DataFrame()
    if campaign == 'repeatcv':
        keys, seed_col = ['exp_name', 'split_seed'], 'split_seed'
    else:
        keys, seed_col = ['exp_name', 'seed'], 'seed'
    rows = []
    for key, grp in d.groupby(keys):
        grp = grp.drop_duplicates(subset='ID', keep='first')
        overall = yazu4.compute_metrics(grp)
        row = {'exp_name': key[0], 'seed': key[1]}
        for met in ['AUC', 'Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'F1']:
            row[met] = overall[met]
        for gname, col in [('A (无史原发)', 'A'), ('B (有史原发)', 'B'),
                           ('C (无史转移)', 'C'), ('D (有史转移)', 'D')]:
            row[col] = yazu4.compute_metrics(grp[grp['Subgroup'] == gname])['Accuracy']
        rows.append(row)
    return pd.DataFrame(rows).sort_values(['exp_name', 'seed']).reset_index(drop=True)


def completeness_report(data):
    """期望 vs 实际：每个战役 (exp, seed/split) 组合的折完成数。"""
    rows = []
    expected = []
    for m in run_campaign.MAIN_MODELS:
        for seed in MAIN_SEEDS:
            expected.append(('main', m['exp_name'], 1988, seed))
    for m in run_campaign.REPEAT_MODELS:
        for ss in REPEAT_SPLIT_SEEDS:
            expected.append(('repeatcv', m['exp_name'], ss, REPEAT_SEED))
    if not data.empty:
        found = (data.groupby(['campaign', 'exp_name', 'split_seed', 'seed'])['fold']
                 .nunique().to_dict())
    else:
        found = {}
    for camp, exp, ss, seed in expected:
        n_folds = found.get((camp, exp, ss, seed), 0)
        rows.append({'campaign': camp, 'exp_name': exp, 'split_seed': ss, 'seed': seed,
                     'folds_done': n_folds, 'complete': n_folds == 5})
    rep = pd.DataFrame(rows)
    return rep


def clopper_pearson(k, n, alpha=0.05):
    """精确二项置信区间（Clopper-Pearson）。k=成功数, n=试验数。"""
    from scipy import stats
    if n == 0:
        return (np.nan, np.nan)
    lo = stats.beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return (float(lo), float(hi))