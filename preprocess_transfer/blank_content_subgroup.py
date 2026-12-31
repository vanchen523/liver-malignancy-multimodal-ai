#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真实CT vs 空白CT 亚组分析（gated 融合头，20 划分 × 5 种子 = 100 run/尺度）。
对每个尺度 {5,50,51,55,56}、每个指标 {AUC,ACC,A,B,C,D}：
  真实均值±SD / 空白均值±SD / Δ(真实−空白) 均值±SD / 胜场(/100 run) / 划分级胜场(/20)
→ 回答「救回/内容效应是否来自 CT 影像内容（而非架构/容量）」。
输出：results/blank_content_subgroup.csv + 控制台表
"""
import pandas as pd, numpy as np, sys, os, itertools
PT = os.path.dirname(os.path.abspath(__file__)); WS = os.path.dirname(PT)
sys.path.insert(0, WS); sys.path.insert(0, PT)
import yazu4
from sklearn.metrics import roc_auc_score

RES = os.path.join(PT, 'results')
SCALES = [5, 50, 51, 55, 56]
SPLITS = [1988] + list(range(2001, 2020))
SEEDS = [22, 53, 84, 115, 146]
SUBS = [('A', yazu4.GROUP_A), ('B', yazu4.GROUP_B), ('C', yazu4.GROUP_C), ('D', yazu4.GROUP_D)]
MET = ['AUC', 'ACC', 'A', 'B', 'C', 'D']


def tag(scale): return '' if scale == 51 else f'_sc{scale}'
def sps(split): return '' if split == 1988 else f'_sp{split}'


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


def collect(kind_suffix, scale):
    out = {}
    for split, seed in itertools.product(SPLITS, SEEDS):
        df = load(f'{RES}/ctfusion_fusion_gated{tag(scale)}{kind_suffix}_s{seed}{sps(split)}_oof.csv')
        if df is not None: out[(split, seed)] = met(df)
    return out


def main():
    rows = []
    print('=' * 118)
    print('真实CT vs 空白CT 亚组分析（gated 融合 · 20划分×5种子=100run/尺度 · Δ=真实−空白 · 正=真实更好）')
    print('=' * 118)
    for scale in SCALES:
        real, blank = collect('', scale), collect('_ctblank', scale)
        common = sorted(set(real) & set(blank))
        if not common:
            print(f'尺度 {scale}: 无配对数据'); continue
        print(f'\n■ 尺度 {scale}（配对 {len(common)} run）')
        print(f"  {'指标':<6}{'真实':<16}{'空白':<16}{'Δ(真实−空白)':<20}{'胜场/100':<11}{'划分级胜场/20':<12}")
        for k in MET:
            rv = np.array([real[c][k] for c in common])
            bv = np.array([blank[c][k] for c in common])
            dv = rv - bv
            # 划分级
            sp_d = []
            for sp in SPLITS:
                ks = [c for c in common if c[0] == sp]
                if ks: sp_d.append(np.mean([real[c][k] - blank[c][k] for c in ks]))
            sp_d = np.array(sp_d)
            unit = '' if k == 'AUC' else 'pp'
            print(f"  {k:<6}{rv.mean():.3f}±{rv.std():.3f}     {bv.mean():.3f}±{bv.std():.3f}     "
                  f"{dv.mean():+.3f}±{dv.std():.3f}{unit:<8}{sum(dv>0):>3}/{len(dv)}      {sum(sp_d>0):>2}/{len(sp_d)}")
            rows.append({'scale': scale, 'metric': k, 'n_pairs': len(common),
                         'real_mean': round(rv.mean(), 4), 'real_sd': round(rv.std(), 4),
                         'blank_mean': round(bv.mean(), 4), 'blank_sd': round(bv.std(), 4),
                         'delta_mean': round(dv.mean(), 4), 'delta_sd': round(dv.std(), 4),
                         'win_run': int(sum(dv > 0)), 'n_run': len(dv),
                         'win_split': int(sum(sp_d > 0)), 'n_split': len(sp_d)})
    pd.DataFrame(rows).to_csv(f'{RES}/blank_content_subgroup.csv', index=False, encoding='utf-8-sig')
    print('\n' + '=' * 118)
    print('已存: results/blank_content_subgroup.csv')


if __name__ == '__main__':
    main()