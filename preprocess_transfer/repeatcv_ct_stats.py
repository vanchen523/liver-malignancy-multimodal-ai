#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""20 划分重复 CV 的 CT 探究模型 · 患者层面统计（回应审稿 R2-重3 / R2-重7）。
输入：results/ctfusion_*_s2026{_sp}_oof.csv + ctstack_*_sc56_s2026{_sp}_oof.csv（20 划分 × 固定训练种子 2026）。
产出：① 逐配置 AUC/亚组 均值±SD；② 配对 Δ（逐划分）均值±SD+胜数；③ 关键 Δ 的患者层面 bootstrap 95%CI（229 患者重采样×1000，跨划分平均）；
④ B 组精确二项（Clopper-Pearson）区间；⑤ 留一法（排除任一亚组患者后定性结论符号是否保持）。
输出 CSV：repeatcv_ct_{summary,paired,patient_boot,binom_B,loo}.csv + 控制台报告。"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

WS = os.environ.get('STUDY_WORKSPACE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(WS); sys.path.insert(0, WS)
import yazu4  # noqa: E402
try:
    from scipy.stats import beta as _beta
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

RES = os.path.join(WS, 'preprocess_transfer', 'results')
SEED = 2026
SPLITS = [1988] + list(range(2001, 2020))
SUBS = [('A', yazu4.GROUP_A), ('B', yazu4.GROUP_B), ('C', yazu4.GROUP_C), ('D', yazu4.GROUP_D)]
SUB_N = {n: len(g) for n, g in SUBS}
CONSIST = {'A': '一致·无史原发', 'B': '矛盾·有史原发', 'C': '矛盾·无史转移', 'D': '一致·有史转移'}

CONFIGS = ['clinical51', 'clinical56', 'gated51', 'gated56',
           'gated_blank51', 'gated_blank56', 'ct51', 'stack_pred56', 'stack_predfeat56']
_KT = {'clinical51': ('clinical', ''), 'clinical56': ('clinical', '_sc56'),
       'gated51': ('fusion_gated', ''), 'gated56': ('fusion_gated', '_sc56'),
       'gated_blank51': ('fusion_gated', '_ctblank'), 'gated_blank56': ('fusion_gated', '_sc56_ctblank'),
       'ct51': ('ct', '')}


def oof_path(cfg, split):
    sp = '' if split == 1988 else f'_sp{split}'
    if cfg.startswith('stack_'):
        meta = 'predfeat' if cfg.startswith('stack_predfeat') else 'pred'
        return os.path.join(RES, f'ctstack_{meta}_sc56_s{SEED}{sp}_oof.csv')
    kind, tag = _KT[cfg]
    return os.path.join(RES, f'ctfusion_{kind}{tag}_s{SEED}{sp}_oof.csv')


def load(cfg, split):
    p = oof_path(cfg, split)
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p, encoding='utf-8-sig').drop_duplicates('id')
    df['id'] = df['id'].astype(str)
    y = df['true_label'].astype(int).values
    pr = (df['probability'].astype(float) >= 0.5).astype(int).values
    return {'id': df['id'].values, 'y': y, 'prob': df['probability'].astype(float).values,
            'correct': (y == pr).astype(int), 'auc': roc_auc_score(y, df['probability'].astype(float))}


def sub_mask(ids):
    out = {}
    for n, g in SUBS:
        out[n] = np.isin(ids, [str(x) for x in g])
    return out


def clopper_pearson(k, n, alpha=0.05):
    """精确二项区间。"""
    if n == 0:
        return (np.nan, np.nan)
    if not HAVE_SCIPY:
        lo = 0.0 if k == 0 else _beta_ppf_approx(alpha / 2, k, n - k + 1)
        hi = 1.0 if k == n else _beta_ppf_approx(1 - alpha / 2, k + 1, n - k)
        return (lo, hi)
    lo = 0.0 if k == 0 else _beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else _beta.ppf(1 - alpha / 2, k + 1, n - k)
    return (lo, hi)


def _beta_ppf_approx(q, a, b):
    # 无 scipy 时的粗略正态近似（仅作 fallback）
    from math import sqrt
    m, s = a / (a + b), sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    from statistics import NormalDist
    return min(max(NormalDist().inv_cdf(q) * s + m, 0.0), 1.0)


def main():
    # 加载全部 (config, split)
    data = {}   # data[cfg][split] = loaded
    for cfg in CONFIGS:
        data[cfg] = {}
        for sp in SPLITS:
            d = load(cfg, sp)
            if d is not None:
                data[cfg][sp] = d
    avail = {cfg: sorted(data[cfg]) for cfg in CONFIGS}
    print('=== 各配置可用划分数 ===')
    for cfg in CONFIGS:
        print(f'  {cfg:<18} {len(avail[cfg])}/20 划分')
    if sum(len(v) for v in avail.values()) == 0:
        print('!! 无数据（runner 尚未产出 seed2026 OOF）'); return
    common = sorted(set.intersection(*[set(avail[c]) for c in CONFIGS if avail[c]])) if any(avail.values()) else []
    print(f'\n共有划分（全配置齐）：{len(common)} 个')

    # ---- ① 逐配置汇总 ----
    summ = []
    for cfg in CONFIGS:
        sps = avail[cfg]
        if not sps:
            continue
        aucs = [data[cfg][s]['auc'] for s in sps]
        row = {'config': cfg, 'n_splits': len(sps), 'AUC_mean': round(float(np.mean(aucs)), 4),
               'AUC_sd': round(float(np.std(aucs, ddof=1)), 4) if len(aucs) > 1 else 0.0}
        for n, _ in SUBS:
            accs, ks = [], []
            for s in sps:
                d = data[cfg][s]; m = sub_mask(d['id'])[n]
                accs.append(d['correct'][m].mean() * 100); ks.append(d['correct'][m].sum())
            row[f'{n}_acc_mean'] = round(float(np.mean(accs)), 2)
            row[f'{n}_acc_sd'] = round(float(np.std(accs, ddof=1)), 2) if len(accs) > 1 else 0.0
            row[f'{n}_k_mean'] = round(float(np.mean(ks)), 2)
        summ.append(row)
    pd.DataFrame(summ).to_csv(os.path.join(RES, 'repeatcv_ct_summary.csv'), index=False, encoding='utf-8-sig')
    print('\n=== ① 逐配置汇总（均值±SD，跨可用划分）===')
    for r in summ:
        print(f"  {r['config']:<18} n={r['n_splits']:>2}  AUC={r['AUC_mean']:.4f}±{r['AUC_sd']:.4f}  "
              f"A={r['A_acc_mean']:.1f} B={r['B_acc_mean']:.1f} C={r['C_acc_mean']:.1f} D={r['D_acc_mean']:.1f}")

    # ---- ② 配对 Δ（逐划分）----
    PAIRS = [('gated51', 'clinical51'), ('gated56', 'clinical56'),
             ('stack_pred56', 'clinical56'), ('stack_predfeat56', 'clinical56'),
             ('gated56', 'gated_blank56'), ('gated51', 'gated_blank51')]
    paired = []
    print('\n=== ② 配对 Δ（row−col，逐划分）===')
    for row_c, col_c in PAIRS:
        sps = sorted(set(avail[row_c]) & set(avail[col_c]))
        if not sps:
            continue
        print(f'  -- {row_c} − {col_c}（{len(sps)} 划分）--')
        for met in ['AUC', 'A', 'B', 'C', 'D']:
            ds = []
            for s in sps:
                dr, dc = data[row_c][s], data[col_c][s]
                if met == 'AUC':
                    ds.append(dr['auc'] - dc['auc'])
                else:
                    m = sub_mask(dr['id'])[met]
                    ds.append((dr['correct'][m].mean() - dc['correct'][m].mean()) * 100)
            ds = np.array(ds)
            paired.append({'row': row_c, 'col': col_c, 'metric': met, 'n_splits': len(ds),
                           'mean': round(float(ds.mean()), 4), 'sd': round(float(ds.std(ddof=1)), 4) if len(ds) > 1 else 0.0,
                           'wins': int((ds > 0).sum())})
            unit = '' if met == 'AUC' else 'pp'
            print(f'     {met}: Δ={ds.mean():+.4f}±{ds.std(ddof=1) if len(ds)>1 else 0:.4f}{unit}  胜{int((ds>0).sum())}/{len(ds)}')
    pd.DataFrame(paired).to_csv(os.path.join(RES, 'repeatcv_ct_paired.csv'), index=False, encoding='utf-8-sig')

    # ---- ③ 患者层面 bootstrap CI（关键 Δ）----
    BOOT = [('gated56', 'clinical56', 'B'), ('gated56', 'clinical56', 'C'),
            ('stack_predfeat56', 'clinical56', 'C'), ('stack_pred56', 'clinical56', 'C'),
            ('gated56', 'gated_blank56', 'B'), ('gated56', 'gated_blank56', 'C')]
    rng = np.random.default_rng(3407)
    boot_rows = []
    print('\n=== ③ 患者层面 bootstrap 95%CI（229 重采样×1000，跨划分平均）===')
    for row_c, col_c, sub in BOOT:
        sps = sorted(set(avail[row_c]) & set(avail[col_c]))
        if not sps or not common:
            continue
        # 用共有划分
        sps = [s for s in sps if s in common] or sps
        N = len(data[row_c][sps[0]]['id'])
        boots = []
        for b in range(1000):
            idx = rng.integers(0, N, N)
            vals = []
            for s in sps:
                dr, dc = data[row_c][s], data[col_c][s]
                m = sub_mask(dr['id'])[sub]
                mi = idx[m]  # 重采样后该亚组患者
                if len(mi) == 0:
                    continue
                vals.append((dr['correct'][mi].mean() - dc['correct'][mi].mean()) * 100)
            if vals:
                boots.append(np.mean(vals))
        boots = np.array(boots)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        pt = np.mean([((data[row_c][s]['correct'][sub_mask(data[row_c][s]['id'])[sub]].mean()
                        - data[col_c][s]['correct'][sub_mask(data[col_c][s]['id'])[sub]].mean()) * 100) for s in sps])
        sig = '显著（CI 不含 0）' if (lo > 0 or hi < 0) else '不显著（CI 含 0）'
        boot_rows.append({'row': row_c, 'col': col_c, 'subgroup': sub, 'n_splits': len(sps),
                          'point_pp': round(pt, 2), 'ci_lo': round(lo, 2), 'ci_hi': round(hi, 2), 'sig': sig})
        print(f'  {row_c} − {col_c} @ {sub}: 点估计 {pt:+.2f}pp  95%CI [{lo:+.2f}, {hi:+.2f}]  {sig}')
    pd.DataFrame(boot_rows).to_csv(os.path.join(RES, 'repeatcv_ct_patient_boot.csv'), index=False, encoding='utf-8-sig')

    # ---- ④ B 组精确二项区间 ----
    print('\n=== ④ B 组（n=13）精确二项 Clopper-Pearson 95%CI（跨划分平均正确数）===')
    binom_rows = []
    for cfg in ['clinical56', 'gated56', 'gated_blank56', 'stack_predfeat56']:
        sps = avail[cfg]
        if not sps:
            continue
        ks = []
        for s in sps:
            d = data[cfg][s]; m = sub_mask(d['id'])['B']
            ks.append(d['correct'][m].sum())
        k_mean = float(np.mean(ks)); n = SUB_N['B']
        lo, hi = clopper_pearson(int(round(k_mean)), n)
        binom_rows.append({'config': cfg, 'B_k_mean': round(k_mean, 2), 'n': n,
                           'acc_mean_pct': round(k_mean / n * 100, 1),
                           'binom_ci_lo_pct': round(lo * 100, 1), 'binom_ci_hi_pct': round(hi * 100, 1)})
        print(f'  {cfg:<18} B 正确 {k_mean:.2f}/{n} = {k_mean/n*100:.1f}%  精确二项 95%CI [{lo*100:.1f}%, {hi*100:.1f}%]')
    pd.DataFrame(binom_rows).to_csv(os.path.join(RES, 'repeatcv_ct_binom_B.csv'), index=False, encoding='utf-8-sig')

    # ---- ⑤ 留一法 ----
    print('\n=== ⑤ 留一法（排除任一亚组患者后，定性结论符号是否保持）===')
    loo_rows = []
    LOO_CLAIMS = [('gated56', 'clinical56', 'B', 'gated 救 B（Δ_B>0）'),
                  ('stack_predfeat56', 'clinical56', 'C', '堆叠救 C（Δ_C>0）')]
    for row_c, col_c, sub, claim in LOO_CLAIMS:
        sps = [s for s in sorted(set(avail[row_c]) & set(avail[col_c])) if s in common] or (sorted(set(avail[row_c]) & set(avail[col_c])))
        if not sps:
            continue
        ids = data[row_c][sps[0]]['id']
        members = [str(x) for x in (yazu4.GROUP_B if sub == 'B' else yazu4.GROUP_C)]
        full_sign = None
        full = np.mean([((data[row_c][s]['correct'][sub_mask(data[row_c][s]['id'])[sub]].mean()
                          - data[col_c][s]['correct'][sub_mask(data[col_c][s]['id'])[sub]].mean()) * 100) for s in sps])
        full_sign = np.sign(full)
        flip = 0; details = []
        for pid in members:
            keep = np.array([i for i, x in enumerate(ids) if x != pid])
            sub_keep = sub_mask(ids)[sub] & (ids != pid)
            d = np.mean([((data[row_c][s]['correct'][sub_keep].mean()
                           - data[col_c][s]['correct'][sub_keep].mean()) * 100) for s in sps])
            if np.sign(d) != full_sign:
                flip += 1; details.append(pid)
        robust = '稳健（无一翻转）' if flip == 0 else f'敏感（{flip}/{len(members)} 排除后翻转）'
        loo_rows.append({'claim': claim, 'row': row_c, 'col': col_c, 'subgroup': sub,
                         'full_delta_pp': round(float(full), 2), 'n_members': len(members),
                         'n_flip': flip, 'robust': robust, 'flip_ids': ';'.join(details[:10])})
        print(f'  {claim}: 全量 Δ={full:+.2f}pp；留一 {robust}' + (f'（翻转例：{details[:5]}）' if details else ''))
    pd.DataFrame(loo_rows).to_csv(os.path.join(RES, 'repeatcv_ct_loo.csv'), index=False, encoding='utf-8-sig')
    print('\n已存: results/repeatcv_ct_{summary,paired,patient_boot,binom_B,loo}.csv')


if __name__ == '__main__':
    main()