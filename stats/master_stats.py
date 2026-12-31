#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stats · 全实验统一统计表聚合脚本
从 OOF 真值（preprocess_transfer/results + logs）统一重算主表，保证口径一致：
  T01 全尺度主表（20 划分×5 种子）：clinical / gated+CT真实 / gated+CT空白 × 尺度{5,50,51,55,56}
  T02 Δ 分解：救回(真实−临床) / 内容(真实−空白) / 架构(空白−临床)，均值±SD + 胜场/100 + 划分级/20
  T03 头对比（尺度51 · split1988×5种子）：clinical/fusion/pca/branch/gated/ct-only
  T04 堆叠（split1988×5种子）：clinical56 vs pred vs predfeat
  T05 rf（split1988×5种子）：rf+51-CT vs rf+51-blank（scaled）
其余已有分析 CSV（repeatcv/标准化/因子/试点/双路线等）原样复制进 tables/。
输出：stats/tables/T0*.csv
"""
import pandas as pd, numpy as np, sys, os, glob, shutil, itertools
WS = os.environ.get('STUDY_WORKSPACE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, WS); sys.path.insert(0, f'{WS}/preprocess_transfer')
import yazu4
from sklearn.metrics import roc_auc_score

RES = f'{WS}/preprocess_transfer/results'; LOG = f'{WS}/preprocess_transfer/logs'
OUT = f'{WS}/stats/tables'
os.makedirs(OUT, exist_ok=True)
SUBS = [('A', yazu4.GROUP_A), ('B', yazu4.GROUP_B), ('C', yazu4.GROUP_C), ('D', yazu4.GROUP_D)]
MET = ['AUC', 'ACC', 'A', 'B', 'C', 'D']
SPLITS = [1988] + list(range(2001, 2020))
SEEDS5 = [22, 53, 84, 115, 146]
SCALES = [5, 50, 51, 55, 56]


def load(path):
    if not os.path.exists(path): return None
    df = pd.read_csv(path, encoding='utf-8-sig').drop_duplicates('id')
    df['id'] = df['id'].astype(str); df['pred'] = (df['probability'] >= 0.5).astype(int)
    return df


def met(df):
    y = df['true_label'].values; pr = df['pred'].values
    r = {'AUC': roc_auc_score(y, df['probability'].values), 'ACC': (y == pr).mean() * 100}
    for n, g in SUBS:
        m = np.isin(df['id'].values, [str(x) for x in g]); r[n] = (y[m] == pr[m]).mean() * 100
    return r


def tag(scale): return '' if scale == 51 else f'_sc{scale}'
def sps(split): return '' if split == 1988 else f'_sp{split}'


def cf(scale, head, split, seed, blank=False):
    suf = '_ctblank' if blank else ''
    sp = '' if split == 1988 else f'_sp{split}'
    return f'{RES}/ctfusion_{head}{tag(scale)}{suf}_s{seed}{sp}_oof.csv'


# ---------- T01/T02 全尺度主表 + Δ分解 ----------
rows01, rows02 = [], []
for scale in SCALES:
    cache = {}
    for kind, blank in [('clinical', False), ('real', False), ('blank', True)]:
        head = 'clinical' if kind == 'clinical' else 'fusion_gated'
        for split, seed in itertools.product(SPLITS, SEEDS5):
            df = load(cf(scale, head, split, seed, blank))
            if df is not None: cache[(kind, split, seed)] = met(df)
    n = sum(1 for k in cache if k[0] == 'clinical')
    print(f'■ 尺度 {scale}（n={n} 配对）')
    line = f"  {'':<12}" + ''.join(f'{m:<16}' for m in MET)
    print(line)
    for kind, name in [('clinical', '纯临床'), ('real', 'gated+CT真实'), ('blank', 'gated+CT空白')]:
        vals = {k: np.array([cache[(kind, s, d)][k] for (kd, s, d) in sorted(cache) if kd == kind]) for k in MET}
        row = {'scale': scale, 'model': name, 'n': len(vals['AUC'])}
        for k in MET:
            row[f'{k}_mean'] = round(float(vals[k].mean()), 4); row[f'{k}_sd'] = round(float(vals[k].std()), 4)
        rows01.append(row)
        print(f'  {name:<12}' + ''.join(
            (f"{vals[k].mean():.4f}±{vals[k].std():.3f}  " if k == 'AUC' else f"{vals[k].mean():.1f}±{vals[k].std():.1f}  ") for k in MET))
    common = sorted(set((s, d) for (kd, s, d) in cache if kd == 'clinical')
                    & set((s, d) for (kd, s, d) in cache if kd == 'real')
                    & set((s, d) for (kd, s, d) in cache if kd == 'blank'))
    for dname, ka, kb in [('救回Δ(真实−临床)', 'real', 'clinical'), ('内容Δ(真实−空白)', 'real', 'blank'), ('架构Δ(空白−临床)', 'blank', 'clinical')]:
        line = f'  {dname:<12}'
        for k in MET:
            dv = np.array([cache[(ka, s, d)][k] - cache[(kb, s, d)][k] for (s, d) in common])
            spd = np.array([dv[[i for i, c in enumerate(common) if c[0] == sp]].mean() for sp in SPLITS])
            unit = f"{dv.mean():+.4f}" if k == 'AUC' else f"{dv.mean():+.1f}"
            line += f"{unit}({(dv>0).sum()}/{len(dv)},划{(spd>0).sum()}/{len(spd)})  "
            rows02.append({'scale': scale, 'delta': dname, 'metric': k, 'mean': round(float(dv.mean()), 4),
                           'sd': round(float(dv.std()), 4), 'win_run': int((dv > 0).sum()), 'n_run': len(dv),
                           'win_split': int((spd > 0).sum()), 'n_split': len(spd)})
        print(line)
pd.DataFrame(rows01).to_csv(f'{OUT}/T01_全尺度主表_20x5.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(rows02).to_csv(f'{OUT}/T02_三方分解_20x5.csv', index=False, encoding='utf-8-sig')

# ---------- T03 头对比（尺度51 · split1988×5种子） ----------
rows03 = []
HEADS = [('纯临床', 'clinical', False), ('naive融合', 'fusion', False), ('PCA融合', 'fusion_pca', False),
         ('分支融合', 'fusion_branch', False), ('门控融合', 'fusion_gated', False), ('门控+CT空白', 'fusion_gated', True),
         ('CT-only', 'ct', False)]
print('\n■ T03 头对比（尺度51 · split1988 · 5种子）')
print(f"  {'':<14}{'AUC':<15}{'ACC':<9}{'A':<8}{'B':<8}{'C':<8}{'D':<8}")
for name, head, blank in HEADS:
    rs = []
    for seed in SEEDS5:
        df = load(cf(51, head, 1988, seed, blank))
        if df is not None: rs.append(met(df))
    if not rs:
        print(f'  {name:<14} 无数据'); continue
    m = {k: np.mean([r[k] for r in rs]) for k in MET}; sd = {k: np.std([r[k] for r in rs]) for k in MET}
    rows03.append({'head': name, 'n': len(rs), **{f'{k}_mean': round(m[k], 4) for k in MET}, **{f'{k}_sd': round(sd[k], 4) for k in MET}})
    print(f"  {name:<14}{m['AUC']:.4f}±{sd['AUC']:.3f} {m['ACC']:.1f}  {m['A']:.1f}    {m['B']:.1f}    {m['C']:.1f}    {m['D']:.1f}")
pd.DataFrame(rows03).to_csv(f'{OUT}/T03_头对比_尺度51.csv', index=False, encoding='utf-8-sig')

# ---------- T04 堆叠（split1988×5种子 vs clinical56） ----------
rows04 = []
print('\n■ T04 堆叠（尺度56 · split1988 · 5种子）')
print(f"  {'':<16}{'AUC':<15}{'ACC':<9}{'A':<8}{'B':<8}{'C':<8}{'D':<8}")
for name, fn in [('纯临床56', lambda s: cf(56, 'clinical', 1988, s)),
                 ('门控融合56', lambda s: cf(56, 'fusion_gated', 1988, s)),
                 ('堆叠pred', lambda s: f'{RES}/ctstack_pred_sc56_s{s}_oof.csv'),
                 ('堆叠predfeat', lambda s: f'{RES}/ctstack_predfeat_sc56_s{s}_oof.csv')]:
    rs = [met(load(fn(s))) for s in SEEDS5]
    rs = [r for r in rs if r is not None]
    if not rs: print(f'  {name:<16} 无数据'); continue
    m = {k: np.mean([r[k] for r in rs]) for k in MET}; sd = {k: np.std([r[k] for r in rs]) for k in MET}
    rows04.append({'model': name, 'n': len(rs), **{f'{k}_mean': round(m[k], 4) for k in MET}, **{f'{k}_sd': round(sd[k], 4) for k in MET}})
    print(f"  {name:<16}{m['AUC']:.4f}±{sd['AUC']:.3f} {m['ACC']:.1f}  {m['A']:.1f}    {m['B']:.1f}    {m['C']:.1f}    {m['D']:.1f}")
pd.DataFrame(rows04).to_csv(f'{OUT}/T04_堆叠_尺度56.csv', index=False, encoding='utf-8-sig')

# ---------- T05 rf（split1988×5种子） ----------
rows05 = []
print('\n■ T05 rf（split1988 · 5种子 · scaled）')
print(f"  {'':<16}{'AUC':<15}{'ACC':<9}{'A':<8}{'B':<8}{'C':<8}{'D':<8}")
for name, fn in [('rf+51-CT', lambda s: f'{LOG}/rf+51-CT_scaled_ss1988_s{s}_oof.csv'),
                 ('rf+51-blank', lambda s: f'{LOG}/rf+51-blank_scaled_ss1988_s{s}_oof.csv'),
                 ('rf+51-blank(raw)', lambda s: f'{LOG}/rf+51-blank_raw_ss1988_s{s}_oof.csv')]:
    rs = [met(load(fn(s))) for s in SEEDS5]; rs = [r for r in rs if r is not None]
    if not rs: print(f'  {name:<16} 无数据'); continue
    m = {k: np.mean([r[k] for r in rs]) for k in MET}; sd = {k: np.std([r[k] for r in rs]) for k in MET}
    rows05.append({'model': name, 'n': len(rs), **{f'{k}_mean': round(m[k], 4) for k in MET}, **{f'{k}_sd': round(sd[k], 4) for k in MET}})
    print(f"  {name:<16}{m['AUC']:.4f}±{sd['AUC']:.3f} {m['ACC']:.1f}  {m['A']:.1f}    {m['B']:.1f}    {m['C']:.1f}    {m['D']:.1f}")
pd.DataFrame(rows05).to_csv(f'{OUT}/T05_rf_split1988_5seed.csv', index=False, encoding='utf-8-sig')

# ---------- 复制既有分析 CSV（统一命名） ----------
COPY = {
    'scale_table_20x5.csv': 'T06_旧20x5尺度表.csv',
    'full_scale_table_20x5.csv': 'T07_全尺度表_含SD.csv',
    'blank_content_subgroup.csv': 'T08_空白内容亚组.csv',
    'three_way_decomposition.csv': 'T09_三方分解_旧版.csv',
    'two_route_scale51.csv': 'T10_双路线_尺度51.csv',
    'rf_pilot_5split.csv': 'T11_rf试点_5划分.csv',
    'rf_vs_ctembedding_scale51.csv': 'T12_rf对比ctembedding.csv',
    'repeatcv_ct_summary.csv': 'T13_repeatcv_seed2026汇总.csv',
    'repeatcv_ct_paired.csv': 'T14_repeatcv_paired.csv',
    'repeatcv_ct_patient_boot.csv': 'T15_repeatcv_患者bootstrap.csv',
    'repeatcv_ct_binom_B.csv': 'T16_repeatcv_B组二项.csv',
    'repeatcv_ct_loo.csv': 'T17_repeatcv_留一划分.csv',
    'stack56_subgroup_counts.csv': 'T18_堆叠56亚组计数.csv',
    'clinical_vs_ct_table.csv': 'T19_临床vsCT_5seed.csv',
    'scale_ct_pairwise.csv': 'T20_尺度gated对比_5seed.csv',
    'scale_ct_perseed_BC.csv': 'T21_尺度gated逐种子BC.csv',
    'scale_ct_subgroup_counts.csv': 'T22_尺度gated亚组计数.csv',
    'clinical4scale_standardization.csv': 'T23_四尺度标准化交叉表.csv',
    'ct_report_delta_50_vs_55.csv': 'T24_CT报告增量50vs55.csv',
    'preprocess_transfer_summary.csv': 'T25_预处理迁移汇总.csv',
    'subgroup_correct_counts_summary.csv': 'T26_亚组正确计数汇总.csv',
    'subgroup_correct_counts_detail.csv': 'T27_亚组正确计数明细.csv',
}
for src, dst in COPY.items():
    p = f'{RES}/{src}'
    if os.path.exists(p): shutil.copy(p, f'{OUT}/{dst}'); print(f'复制 {src} → {dst}')
    else: print(f'⚠️ 缺 {src}')
for sc in [5, 50, 51, 55, 56]:
    p = f'{RES}/Clinical{sc}_subgroup_transfer.csv'
    if os.path.exists(p): shutil.copy(p, f'{OUT}/T28_Clinical{sc}_迁移.csv')
for fs in [5, 55, 56]:
    p = f'{RES}/SSM_fs{fs}_subgroup_transfer.csv'
    if os.path.exists(p): shutil.copy(p, f'{OUT}/T29_SSM_fs{fs}_迁移.csv')
print('\nDONE → stats/tables/')