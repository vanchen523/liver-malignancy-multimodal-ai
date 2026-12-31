#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P3 加分项后处理：① 阈值敏感性（救回是否 pred≥0.5 特异）② 双路线正式检验（rf−gated ΔAUC 配对bootstrap）
输出：stats/gap_analysis/G07_阈值敏感性.csv、G08_双路线bootstrap.csv
"""
import sys, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
WS = os.environ.get('STUDY_WORKSPACE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, WS); sys.path.insert(0, f'{WS}/preprocess_transfer')
import yazu4
RES = f'{WS}/preprocess_transfer/results'; LOG = f'{WS}/preprocess_transfer/logs'
OUT = f'{WS}/stats/gap_analysis'
SUBS = {'B': [str(x) for x in yazu4.GROUP_B], 'C': [str(x) for x in yazu4.GROUP_C]}
SPLITS = [1988] + list(range(2001, 2020)); SEEDS = [22, 53, 84, 115, 146]
rng = np.random.default_rng(2026)


def load(path):
    if not os.path.exists(path): return None
    df = pd.read_csv(path, encoding='utf-8-sig').drop_duplicates('id')
    df['id'] = df['id'].astype(str)
    return df


def tag(scale): return '' if scale == 51 else f'_sc{scale}'
def sps(split): return '' if split == 1988 else f'_sp{split}'

# ---------- ① 阈值敏感性（尺度51/56，20×5，gated真实 vs 临床） ----------
print('=' * 100); print('① 阈值敏感性：救回ΔB/ΔC 在多个阈值下是否稳健（尺度51/56，20划分×5种子）'); print('=' * 100)
rows = []
for scale in [51, 56]:
    for thr in [0.3, 0.4, 0.5, 0.6, 0.7]:
        line = f'  sc{scale} thr={thr}: '
        for sub, gids in SUBS.items():
            diffs = []
            for split, seed in [(s, d) for s in SPLITS for d in SEEDS]:
                f1 = load(f'{RES}/ctfusion_fusion_gated{tag(scale)}_s{seed}{sps(split)}_oof.csv')
                f2 = load(f'{RES}/ctfusion_clinical{tag(scale)}_s{seed}{sps(split)}_oof.csv')
                if f1 is None or f2 is None: continue
                m1 = f1['id'].isin(gids); m2 = f2['id'].isin(gids)
                a1 = (f1.loc[m1, 'probability'].values >= thr).astype(int) == f1.loc[m1, 'true_label'].values
                a2 = (f2.loc[m2, 'probability'].values >= thr).astype(int) == f2.loc[m2, 'true_label'].values
                diffs.append((a1.mean() - a2.mean()) * 100)
            dv = np.array(diffs)
            line += f'{sub} {dv.mean():+.1f}pp({(dv>0).sum()}/{len(dv)})  '
            rows.append({'scale': scale, 'threshold': thr, 'subgroup': sub, 'delta_pp': round(dv.mean(), 2),
                         'win_run': int((dv > 0).sum()), 'n_run': len(dv)})
        print(line)
pd.DataFrame(rows).to_csv(f'{OUT}/G07_阈值敏感性.csv', index=False, encoding='utf-8-sig')

# ---------- ② 双路线正式检验：rf+51-CT − gated51（split1988×5种子，患者bootstrap） ----------
print('\n' + '=' * 100); print('② 双路线检验：ΔAUC(rf+51-CT − gated51) 患者配对bootstrap（split1988×5种子）'); print('=' * 100)
rf_probs, gt_probs = {}, {}
for seed in SEEDS:
    f1 = load(f'{LOG}/rf+51-CT_scaled_ss1988_s{seed}_oof.csv')
    f2 = load(f'{RES}/ctfusion_fusion_gated_s{seed}_oof.csv')
    if f1 is None or f2 is None: continue
    for pid, p in zip(f1['id'], f1['probability']): rf_probs.setdefault(pid, []).append(p)
    for pid, p in zip(f2['id'], f2['probability']): gt_probs.setdefault(pid, []).append(p)
ids = sorted(set(rf_probs) & set(gt_probs))
y = None
f0 = load(f'{RES}/ctfusion_fusion_gated_s22_oof.csv')
y = dict(zip(f0['id'].astype(str), f0['true_label']))
yarr = np.array([y[p] for p in ids])
rf_arr = np.array([np.mean(rf_probs[p]) for p in ids])
gt_arr = np.array([np.mean(gt_probs[p]) for p in ids])
auc_rf = roc_auc_score(yarr, rf_arr); auc_gt = roc_auc_score(yarr, gt_arr)
obs = auc_rf - auc_gt
bs = []
n = len(ids)
for b in range(2000):
    idx = rng.integers(0, n, n)
    if len(np.unique(yarr[idx])) < 2: continue
    bs.append(roc_auc_score(yarr[idx], rf_arr[idx]) - roc_auc_score(yarr[idx], gt_arr[idx]))
bs = np.array(bs)
lo, hi = np.percentile(bs, [2.5, 97.5])
p2 = min(1.0, 2 * min((bs <= 0).sum(), (bs >= 0).sum()) / (len(bs) + 1))
print(f'  AUC: rf+51-CT {auc_rf:.4f} vs gated51 {auc_gt:.4f}  Δ={obs:+.4f}  95%CI[{lo:+.4f},{hi:+.4f}]  p={p2:.3f}')
print(f'  → ' + ('rf 显著优于 gated' if lo > 0 else 'gated 显著优于 rf' if hi < 0 else 'CI 含 0：两路线 AUC 差异不显著'))
pd.DataFrame([{'comparison': 'rf+51-CT − gated51', 'auc_rf': round(auc_rf, 4), 'auc_gated': round(auc_gt, 4),
               'delta': round(obs, 4), 'ci_lo': round(lo, 4), 'ci_hi': round(hi, 4), 'p_boot2': round(p2, 4), 'n_pat': n}]
             ).to_csv(f'{OUT}/G08_双路线bootstrap.csv', index=False, encoding='utf-8-sig')
print('\nDONE → G07/G08')