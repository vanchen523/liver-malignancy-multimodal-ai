#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""尺度51 双路线对照：ct_embeddings 路线 vs 原 rf 路线（SimpleAxialClassifier 真实体积端到端）。
口径：split1988 × 5 种子（22/53/84/115/146）· scaled · pred≥0.5 · 229 队列。
  纯临床            ctfusion_clinical_s{seed}
  ct路线+CT真实     ctfusion_fusion_gated_s{seed}        （ct_embeddings 门控融合）
  ct路线+CT空白     ctfusion_fusion_gated_ctblank_s{seed}
  rf路线+CT真实     logs/rf+51-CT_scaled_ss1988_s{seed}  （原 rf 路线·真实体积端到端）
  rf路线+CT空白     logs/rf+51-blank_scaled_ss1988_s{seed}
Δ（5 种子配对，胜场/5）：
  ct路线救回 = ct真实 − 临床      ct路线内容 = ct真实 − ct空白
  rf路线救回 = rf真实 − 临床      rf路线内容 = rf真实 − rf空白
  跨路线     = rf真实 − ct真实    （两条真实CT路线孰优）
注：rf 仅 split1988×5种子（rf 跑 20 划分 ~200 GPU-h 不现实）；其余尺度无 rf 路线（迁移协议下）。
输出：results/two_route_scale51.csv + 控制台表
"""
import pandas as pd, numpy as np, sys, os
PT = os.path.dirname(os.path.abspath(__file__)); WS = os.path.dirname(PT)
sys.path.insert(0, WS); sys.path.insert(0, PT)
import yazu4
from sklearn.metrics import roc_auc_score

RES = os.path.join(PT, 'results'); LOG = os.path.join(PT, 'logs')
SEEDS = [22, 53, 84, 115, 146]
SUBS = [('A', yazu4.GROUP_A), ('B', yazu4.GROUP_B), ('C', yazu4.GROUP_C), ('D', yazu4.GROUP_D)]
MET = ['AUC', 'ACC', 'A', 'B', 'C', 'D']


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


CFGS = [
    ('纯临床',            lambda s: f'{RES}/ctfusion_clinical_s{s}_oof.csv'),
    ('ct路线 +CT真实',    lambda s: f'{RES}/ctfusion_fusion_gated_s{s}_oof.csv'),
    ('ct路线 +CT空白',    lambda s: f'{RES}/ctfusion_fusion_gated_ctblank_s{s}_oof.csv'),
    ('rf路线 +CT真实',    lambda s: f'{LOG}/rf+51-CT_scaled_ss1988_s{s}_oof.csv'),
    ('rf路线 +CT空白',    lambda s: f'{LOG}/rf+51-blank_scaled_ss1988_s{s}_oof.csv'),
]


def main():
    data = {}
    print('=' * 116)
    print('尺度51 双路线对照：ct_embeddings vs 原rf路线 · split1988 × 5种子 · scaled · pred≥0.5 · 229')
    print('=' * 116)
    print(f"{'':<16}{'AUC':<15}{'ACC':<13}{'A':<8}{'B':<8}{'C':<8}{'D':<8}")
    for name, fn in CFGS:
        rs = [met(load(fn(s))) for s in SEEDS if load(fn(s)) is not None]
        if not rs:
            print(f'{name:<16} 无数据'); continue
        data[name] = rs
        m = {k: np.mean([r[k] for r in rs]) for k in MET}
        sd = {k: np.std([r[k] for r in rs]) for k in MET}
        print(f"{name:<16}{m['AUC']:.4f}±{sd['AUC']:.3f} {m['ACC']:.1f}±{sd['ACC']:.1f} "
              f"{m['A']:.1f}    {m['B']:.1f}    {m['C']:.1f}    {m['D']:.1f}")

    def delta(na, nb, label):
        if na not in data or nb not in data:
            print(f'{label:<22} 缺数据'); return
        ra, rb = data[na], data[nb]
        n = min(len(ra), len(rb))
        line = f'{label:<22}'
        rows = []
        for k in MET:
            d = np.array([ra[i][k] - rb[i][k] for i in range(n)])
            unit = '' if k == 'AUC' else 'pp'
            line += f"{d.mean():+.3f}({(d>0).sum()}/{n}){' ' if k=='AUC' else ''}"
            rows.append({'delta': label, 'metric': k, 'mean': round(d.mean(), 4), 'sd': round(d.std(), 4),
                         'win': int((d > 0).sum()), 'n': n})
        print(line)
        return rows

    print('-' * 116)
    allrows = []
    for lab, (na, nb) in {
        'ct路线救回(真实−临床)': ('ct路线 +CT真实', '纯临床'),
        'ct路线内容(真实−空白)': ('ct路线 +CT真实', 'ct路线 +CT空白'),
        'rf路线救回(真实−临床)': ('rf路线 +CT真实', '纯临床'),
        'rf路线内容(真实−空白)': ('rf路线 +CT真实', 'rf路线 +CT空白'),
        '跨路线(rf真实−ct真实)': ('rf路线 +CT真实', 'ct路线 +CT真实'),
    }.items():
        r = delta(na, nb, lab)
        if r: allrows += r
    pd.DataFrame(allrows).to_csv(f'{RES}/two_route_scale51.csv', index=False, encoding='utf-8-sig')
    print('\n已存: results/two_route_scale51.csv')


if __name__ == '__main__':
    main()