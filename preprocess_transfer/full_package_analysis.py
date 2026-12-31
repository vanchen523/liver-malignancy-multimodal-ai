#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""完整分析包（Option B 数据齐后）：
Part A 全尺度表：clinical / gated(真实CT) / gated(空白CT) × 5 尺度，20 划分×5 种子（100 run/配置）
        → 均值±SD；Δ救回(gated真实−clinical)；Δ内容(gated真实−gated空白)；胜场
Part B 尺度51 rf 对比（split1988×5种子）：clinical51 / gated51(ct_embeddings) / rf+51-CT(真实体积端到端)
"""
import pandas as pd, numpy as np, sys, os, itertools
PT = os.path.dirname(os.path.abspath(__file__)); WS = os.path.dirname(PT)
sys.path.insert(0, WS); sys.path.insert(0, PT)
import yazu4
from sklearn.metrics import roc_auc_score

RES = os.path.join(PT, 'results'); LOG = os.path.join(PT, 'logs')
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


def collect(pathfn):
    out, miss = {}, []
    for split, seed in itertools.product(SPLITS, SEEDS):
        df = load(pathfn(seed, split))
        if df is None: miss.append((split, seed))
        else: out[(split, seed)] = met(df)
    return out, miss


def ms(v): a = np.array(v); return a.mean(), a.std()


def partA():
    print('=' * 110)
    print('Part A · 全尺度表：临床 / 临床+CT(真实) / 临床+CT(空白) · 20划分×5种子 · scaled · pred≥0.5 · 229')
    print('=' * 110)
    rows = []
    data = {}
    for scale in SCALES:
        for name, fn in [('临床', lambda s, sp: f'{RES}/ctfusion_clinical{tag(scale)}_s{s}{sps(sp)}_oof.csv'),
                         ('+CT真实', lambda s, sp: f'{RES}/ctfusion_fusion_gated{tag(scale)}_s{s}{sps(sp)}_oof.csv'),
                         ('+CT空白', lambda s, sp: f'{RES}/ctfusion_fusion_gated{tag(scale)}_ctblank_s{s}{sps(sp)}_oof.csv')]:
            d, miss = collect(fn); data[(name, scale)] = d
            if miss: print(f'  [warn] {name} sc{scale} 缺{len(miss)}')
    print(f"{'尺度':<4}{'模型':<9}{'n':<5}{'AUC':<15}{'ACC':<14}{'A':<7}{'B':<7}{'C':<7}{'D':<7}")
    for scale in SCALES:
        for name in ['临床', '+CT真实', '+CT空白']:
            d = data[(name, scale)]
            if not d: continue
            m = {k: ms([v[k] for v in d.values()]) for k in MET}
            print(f"{scale:<4}{name:<9}{len(d):<5}{m['AUC'][0]:.3f}±{m['AUC'][1]:.3f} {m['ACC'][0]:.1f}±{m['ACC'][1]:.1f} "
                  f"{m['A'][0]:.1f}  {m['B'][0]:.1f}  {m['C'][0]:.1f}  {m['D'][0]:.1f}")
            rows.append({'scale': scale, 'model': name, 'n': len(d),
                         **{f'{k}_mean': round(m[k][0], 4) for k in MET}, **{f'{k}_sd': round(m[k][1], 4) for k in MET}})
        # Δ救回（真实−临床）+ Δ内容（真实−空白）
        dc, dr, db = data[('临床', scale)], data[('+CT真实', scale)], data[('+CT空白', scale)]
        common = sorted(set(dc) & set(dr) & set(db))
        if common:
            def dstat(a, b, k):  # a−b
                v = [a[c][k] - b[c][k] for c in common]
                # 划分级
                sp_lv = []
                for sp in SPLITS:
                    ks = [c for c in common if c[0] == sp]
                    if ks: sp_lv.append(np.mean([a[c][k] - b[c][k] for c in ks]))
                return np.mean(v), sum(x > 0 for x in v), len(v), np.mean(sp_lv), sum(x > 0 for x in sp_lv), len(sp_lv)
            ra, rn, rt, rsa, rsn, rst = dstat(dr, dc, 'AUC')
            rb, rbn, rbt, rsb, rsbn, rsbt = dstat(dr, dc, 'B')
            rc, rcn, rct, rsc, rscn, rsct = dstat(dr, dc, 'C')
            cb, cbn, cbt, csb, csbn, csbt = dstat(dr, db, 'B')
            cc, ccn, cct, csc, cscn, csct = dstat(dr, db, 'C')
            print(f"   救回(真实−临床): AUC {ra:+.3f}(胜{rn}/{rt}) B {rb:+.1f}pp(胜{rbn}/{rbt},划分{rsbn}/{rsbt}) C {rc:+.1f}pp(胜{rcn}/{rct},划分{rscn}/{rsct})")
            print(f"   内容(真实−空白): B {cb:+.1f}pp(胜{cbn}/{cbt},划分{csbn}/{csbt}) C {cc:+.1f}pp(胜{ccn}/{cct},划分{cscn}/{csct})")
    pd.DataFrame(rows).to_csv(f'{RES}/full_scale_table_20x5.csv', index=False, encoding='utf-8-sig')
    print('已存: results/full_scale_table_20x5.csv')


def partB():
    print('\n' + '=' * 110)
    print('Part B · 尺度51 ct_embeddings vs RF端到端（split1988 × 5种子）· scaled')
    print('=' * 110)
    rows = []
    cfgs = [('临床51(ctfusion)', lambda s: f'{RES}/ctfusion_clinical_s{s}_oof.csv'),
            ('临床+CT·ct_embeddings(gated51)', lambda s: f'{RES}/ctfusion_fusion_gated_s{s}_oof.csv'),
            ('临床+CT·RF端到端(rf+51-CT)', lambda s: f'{LOG}/rf+51-CT_scaled_ss1988_s{s}_oof.csv')]
    print(f"{'模型':<34}{'n':<4}{'AUC':<15}{'ACC':<13}{'A':<7}{'B':<7}{'C':<7}{'D':<7}")
    for name, fn in cfgs:
        rs = []
        for s in SEEDS:
            df = load(fn(s))
            if df is not None: rs.append(met(df))
        if not rs: print(f'{name:<34} 无数据'); continue
        m = {k: np.mean([r[k] for r in rs]) for k in MET}
        print(f"{name:<34}{len(rs):<4}{m['AUC']:.4f}      {m['ACC']:.1f}      {m['A']:.1f}  {m['B']:.1f}  {m['C']:.1f}  {m['D']:.1f}")
        rows.append({'model': name, 'n': len(rs), **{f'{k}_mean': round(m[k], 4) for k in MET}})
    pd.DataFrame(rows).to_csv(f'{RES}/rf_vs_ctembedding_scale51.csv', index=False, encoding='utf-8-sig')
    print('已存: results/rf_vs_ctembedding_scale51.csv')


if __name__ == '__main__':
    partA(); partB()