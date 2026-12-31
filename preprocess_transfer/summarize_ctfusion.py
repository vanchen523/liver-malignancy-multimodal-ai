#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ctfusion 汇总：clinical / ct / fusion 三头 × 3 种子的 AUC + 亚组(A/B/C/D) Acc 对比。
重点：fusion 的 B/C 是否 > clinical-only（CT 是否救回矛盾亚组）。yazu4 论文口径亚组。"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

WS = os.environ.get('STUDY_WORKSPACE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, WS)
import yazu4
RES = os.path.join(WS, 'preprocess_transfer', 'results')
SEEDS = [22, 53, 84, 115, 146]
HEADS = ['clinical', 'ct', 'fusion', 'fusion_pca', 'fusion_branch', 'fusion_gated']
SUBS = [('A', yazu4.GROUP_A, '一致·无史原发'), ('B', yazu4.GROUP_B, '矛盾·有史原发'),
        ('C', yazu4.GROUP_C, '矛盾·无史转移'), ('D', yazu4.GROUP_D, '一致·有史转移')]

def sub_of(ids):
    a = np.asarray(ids, dtype=str)
    out = np.full(len(a), 'Other', dtype=object)
    for name, grp, _ in SUBS:
        out[np.isin(a, [str(g) for g in grp])] = name
    return out

rows = []
for head in HEADS:
    for seed in SEEDS:
        p = os.path.join(RES, f'ctfusion_{head}_s{seed}_oof.csv')
        if not os.path.exists(p):
            print(f'[skip] {head} s{seed} 缺'); continue
        df = pd.read_csv(p).drop_duplicates(subset='id')
        df['id'] = df['id'].astype(str)
        y = df['true_label'].astype(int).values
        prob = df['probability'].astype(float).values
        pred = (prob >= 0.5).astype(int)
        sg = sub_of(df['id'].values)
        r = {'head': head, 'seed': seed, 'AUC': roc_auc_score(y, prob),
             'Acc': accuracy_score(y, pred) * 100}
        for name, grp, _ in SUBS:
            m = (sg == name)
            r[f'Acc_{name}'] = accuracy_score(y[m], pred[m]) * 100 if m.sum() else np.nan
            r[f'n_{name}'] = int(m.sum())
        rows.append(r)

s = pd.DataFrame(rows)
print('=' * 78)
print('ctfusion 三头对比（scaled 协议、3 种子 22/53/84、yazu4 亚组）')
print('=' * 78)
for head in HEADS:
    h = s[s['head'] == head]
    if not len(h): continue
    print(f'\n### {head}  (n_seeds={len(h)})')
    print(f'  AUC = {h.AUC.mean():.4f} ± {h.AUC.std(ddof=1):.4f}   总Acc = {h.Acc.mean():.2f}%')
    for name, grp, tag in SUBS:
        n = int(h[f'n_{name}'].iloc[0])
        print(f'  {name} {tag}(n={n:>3}): Acc = {h[f"Acc_{name}"].mean():6.2f}% ± {h[f"Acc_{name}"].std(ddof=1):5.2f}')

# 头间对比：fusion vs clinical 的 B/C
print('\n' + '=' * 78)
print('关键对比：CT 是否救回 B/C（fusion − clinical，逐种子配对）')
print('=' * 78)
cl = {r['seed']: r for _, r in s[s['head'] == 'clinical'].iterrows()}
fu = {r['seed']: r for _, r in s[s['head'] == 'fusion'].iterrows()}
common = sorted(set(cl) & set(fu))
for name, grp, tag in SUBS:
    d = np.array([fu[sd][f'Acc_{name}'] - cl[sd][f'Acc_{name}'] for sd in common])
    cm = np.mean([cl[sd][f'Acc_{name}'] for sd in common])
    fm = np.mean([fu[sd][f'Acc_{name}'] for sd in common])
    print(f'  {name} {tag}: clinical={cm:6.2f}%  fusion={fm:6.2f}%  Δ={d.mean():+6.2f}  胜{int((d>0).sum())}/{len(d)}')
d_auc = np.array([fu[sd]['AUC'] - cl[sd]['AUC'] for sd in common])
print(f'  总AUC: clinical={np.mean([cl[sd]["AUC"] for sd in common]):.4f}  fusion={np.mean([fu[sd]["AUC"] for sd in common]):.4f}  Δ={d_auc.mean():+.4f}  胜{int((d_auc>0).sum())}/{len(d_auc)}')
s.to_csv(os.path.join(RES, 'ctfusion_summary.csv'), index=False, encoding='utf-8-sig')
print(f'\n[saved] {RES}/ctfusion_summary.csv')