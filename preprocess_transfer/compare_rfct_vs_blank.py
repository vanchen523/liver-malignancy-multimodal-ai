#!/usr/bin/env python3
"""rf+51-CT vs rf+51-blank 配对亚组比较（scaled、共同种子逐种子配对 Δ + 胜数）。
新文件，仅只读 OOF + yazu4；不改战役代码。口径同 ssm_subgroup_transfer.py。"""
import sys, os
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE not in sys.path:
    sys.path.insert(0, WORKSPACE)
import yazu4  # noqa: E402

LOG = os.path.join(WORKSPACE, 'preprocess_transfer', 'logs')
SPLIT = 1988
SEEDS = [22, 53, 84]
SUBGROUPS = [('A', yazu4.GROUP_A), ('B', yazu4.GROUP_B),
             ('C', yazu4.GROUP_C), ('D', yazu4.GROUP_D)]
CONSIST = {'A': '一致·无史原发(红利)', 'B': '矛盾·有史原发(代价)',
           'C': '矛盾·无史转移(代价)', 'D': '一致·有史转移(红利)'}


def subgroup_array(ids):
    a = np.asarray(ids, dtype=str)
    out = np.full(len(a), 'Other', dtype=object)
    for name, grp in SUBGROUPS:
        out[np.isin(a, [str(g) for g in grp])] = name
    return out


def load(exp, seed):
    p = os.path.join(LOG, f'{exp}_scaled_ss{SPLIT}_s{seed}_oof.csv')
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p).drop_duplicates(subset='id', keep='first')
    df['id'] = df['id'].astype(str)
    df['subgroup'] = subgroup_array(df['id'].values)
    return df


def metrics(df):
    y = df['true_label'].astype(int).values
    pred = df['predicted_label'].astype(int).values
    prob = df['probability'].astype(float).values
    row = {'AUC': roc_auc_score(y, prob), 'Acc': accuracy_score(y, pred) * 100.0}
    for name, _ in SUBGROUPS:
        m = (df['subgroup'].values == name)
        row[name] = accuracy_score(y[m], pred[m]) * 100.0 if m.sum() else np.nan
    return row


def main():
    rows_ct, rows_bl, used = [], [], []
    for seed in SEEDS:
        d_ct, d_bl = load('rf+51-CT', seed), load('rf+51-blank', seed)
        if d_ct is None or d_bl is None:
            print(f'[skip] seed {seed}: CT={d_ct is not None} blank={d_bl is not None}')
            continue
        rows_ct.append(metrics(d_ct)); rows_bl.append(metrics(d_bl)); used.append(seed)
    if not rows_ct:
        print('无共同种子 OOF'); return
    ct, bl = pd.DataFrame(rows_ct), pd.DataFrame(rows_bl)
    print(f'=== rf+51-CT vs rf+51-blank 配对亚组（scaled, n_seeds={len(ct)}, seeds={used}）===')
    print(f'  {"指标":6} {"rf+51-CT(fp32)":>20} {"rf+51-blank(amp)":>20} {"Δ(CT−blank)":>22} {"CT胜":>6}')
    for col in ['AUC', 'Acc', 'A', 'B', 'C', 'D']:
        cm, cs = ct[col].mean(), ct[col].std(ddof=1)
        bm, bs = bl[col].mean(), bl[col].std(ddof=1)
        d = ct[col].values - bl[col].values
        wins = int((d > 0).sum())
        if col == 'AUC':
            print(f'  {col:6} {cm:9.4f}±{cs:7.4f}      {bm:9.4f}±{bs:7.4f}      {d.mean():+9.4f}±{d.std(ddof=1):7.4f}     {wins}/{len(d)}')
        elif col == 'Acc':
            print(f'  {col:6} {cm:9.2f}±{cs:5.2f} %   {bm:9.2f}±{bs:5.2f} %   {d.mean():+9.2f}±{d.std(ddof=1):5.2f} pp    {wins}/{len(d)}  [总Acc]')
        else:
            print(f'  {col:6} {cm:9.2f}±{cs:5.2f} %   {bm:9.2f}±{bs:5.2f} %   {d.mean():+9.2f}±{d.std(ddof=1):5.2f} pp    {wins}/{len(d)}  [{CONSIST[col]}]')
    print('\n  逐种子 C 亚组 Acc%：')
    for i, s in enumerate(used):
        print(f'    seed {s}: CT={ct.C.iloc[i]:.1f}  blank={bl.C.iloc[i]:.1f}  Δ={ct.C.iloc[i]-bl.C.iloc[i]:+.1f}')
    print('  逐种子 B 亚组 Acc%：')
    for i, s in enumerate(used):
        print(f'    seed {s}: CT={ct.B.iloc[i]:.1f}  blank={bl.B.iloc[i]:.1f}  Δ={ct.B.iloc[i]-bl.B.iloc[i]:+.1f}')


if __name__ == '__main__':
    main()