#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""亚组专项分析（回应 R2-重7：亚组 B 仅 13 例，结论是否稳健）。

对主重跑（10 种子）的 OOF 预测：
  1. 亚组 B（有史原发，13 例）与 D（有史转移，60 例）逐模型：
     - 每种子准确率（10 个值）+ 跨种子 mean±SD
     - 逐种子精确二项 CI（Clopper-Pearson，跨种子取均值；不合并 n——
       合并 10 种子会把 B 组 n 从 13 虚增到 130，CI 过窄，已废弃）
     - 患者层面 bootstrap CI（重采样患者，患者准确率=跨种子均值）
     - 种子层面 BCa bootstrap CI（重采样种子，供对照）
  2. Clinical56 vs Clinical55 在亚组 B 上的 McNemar 配对检验
     （逐种子 + 患者多数票合并两种口径）
  3. 留一法（LOO）：逐一剔除 B 组某患者后重算准确率 → 范围 [min, max]，
     验证结论不被单一患者驱动
  4. 亚组 A/C 同口径摘要（对照）

输出（rerun/analysis/results/subgroup/）：
  subgroup_B_analysis.csv / subgroup_D_analysis.csv / subgroup_AC_summary.csv
  mcnemar_C56_vs_C55_B.csv / leave_one_out_B.csv

用法：python3 rerun/analysis/subgroup_analysis.py
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

import common as C
import yazu4


def subgroup_stats(data, subgroup_label, out_csv, models=None):
    """逐模型的亚组准确率：每种子值 + 逐种子精确CI + 患者/种子层面 bootstrap CI。"""
    d = data[(data['campaign'] == 'main') & (data['Subgroup'] == subgroup_label)]
    if d.empty:
        print(f'⚠️ 亚组 {subgroup_label} 无数据')
        return None
    ids = sorted(d['ID'].unique())
    rows = []
    for exp, grp_exp in d.groupby('exp_name'):
        if models and exp not in models:
            continue
        per_seed = []
        cp_lo_s, cp_hi_s = [], []
        total_k, total_n = 0, 0
        patient_correct = {}   # id -> 跨种子 correct 列表
        for seed, grp in grp_exp.groupby('seed'):
            grp = grp.drop_duplicates(subset='ID', keep='first')
            k = int((grp['Predicted_Label'] == grp['True_Label']).sum())
            n = len(grp)
            per_seed.append(k / n if n else np.nan)
            if n:
                # 逐种子精确二项 CI（n=亚组人数，如 B=13；不合并种子）
                cp_lo, cp_hi = C.clopper_pearson(k, n)
                cp_lo_s.append(cp_lo)
                cp_hi_s.append(cp_hi)
            total_k += k
            total_n += n
            for _, r in grp.iterrows():
                patient_correct.setdefault(r['ID'], []).append(
                    int(r['Predicted_Label'] == r['True_Label']))
        per_seed = np.array(per_seed, dtype=float)
        per_seed = per_seed[~np.isnan(per_seed)]
        # 逐种子 CP CI 的跨种子均值
        cp_lo = float(np.mean(cp_lo_s)) if cp_lo_s else np.nan
        cp_hi = float(np.mean(cp_hi_s)) if cp_hi_s else np.nan
        # 患者层面 bootstrap CI：重采样患者（有放回），患者准确率=跨种子均值
        pat_acc = np.array([np.mean(v) for v in patient_correct.values()])
        rng = np.random.default_rng(42)
        bs = [rng.choice(pat_acc, size=len(pat_acc), replace=True).mean()
              for _ in range(2000)]
        p_lo, p_hi = np.quantile(bs, [0.025, 0.975])
        # 种子层面 BCa bootstrap CI（重采样种子，对照口径）
        if len(per_seed) > 1:
            try:
                res = stats.bootstrap((per_seed,), np.mean, confidence_level=0.95,
                                      n_resamples=2000, method='BCa', random_state=42)
                b_lo, b_hi = res.confidence_interval.low, res.confidence_interval.high
            except Exception:  # noqa: BLE001
                bs2 = [np.mean(rng.choice(per_seed, size=len(per_seed), replace=True))
                       for _ in range(2000)]
                b_lo, b_hi = np.quantile(bs2, [0.025, 0.975])
        else:
            b_lo = b_hi = np.nan
        rows.append({
            'exp_name': exp, 'n_subgroup': len(pat_acc),
            'n_seeds': len(per_seed),
            'acc_mean_over_seeds': per_seed.mean() if len(per_seed) else np.nan,
            'acc_std_over_seeds': per_seed.std(ddof=1) if len(per_seed) > 1 else np.nan,
            'acc_min_seed': per_seed.min() if len(per_seed) else np.nan,
            'acc_max_seed': per_seed.max() if len(per_seed) else np.nan,
            'cp_lo_mean_over_seeds': cp_lo, 'cp_hi_mean_over_seeds': cp_hi,
            'boot_patient_lo': p_lo, 'boot_patient_hi': p_hi,
            'boot_seed_lo': b_lo, 'boot_seed_hi': b_hi,
            'pooled_correct_descriptive': total_k,
            'pooled_total_descriptive': total_n,
        })
    df = pd.DataFrame(rows).sort_values('exp_name')
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f'📊 亚组 {subgroup_label} 分析已保存: {out_csv}（亚组人数 {len(ids)}）')
    return df


def mcnemar_B(data, out_dir):
    """Clinical56 vs Clinical55 在亚组 B 上的 McNemar 配对检验。"""
    d = data[(data['campaign'] == 'main')
             & (data['Subgroup'] == 'B (有史原发)')
             & (data['exp_name'].isin(['Clinical56', 'Clinical55']))]
    if d.empty:
        print('⚠️ McNemar 数据不足')
        return None
    piv = d.pivot_table(index=['seed', 'ID'], columns='exp_name',
                        values='Predicted_Label', aggfunc='first')
    records = []
    # 逐种子 McNemar
    for seed, grp in piv.groupby('seed'):
        c56 = grp['Clinical56']
        c55 = grp['Clinical55']
        b01 = int(((c56 == 1) & (c55 == 0)).sum())  # 56对55错
        b10 = int(((c56 == 0) & (c55 == 1)).sum())  # 56错55对
        # McNemar 精确检验（二项）
        n_disc = b01 + b10
        if n_disc > 0:
            p = stats.binomtest(b01, n_disc, 0.5).pvalue
        else:
            p = 1.0
        records.append({'scope': f'seed{seed}', 'b01_C56only': b01,
                        'b10_C55only': b10, 'mcnemar_p': p})
    # 患者多数票（跨10种子）
    majority = (piv.groupby('ID')[['Clinical56', 'Clinical55']].mean() > 0.5).astype(int)
    b01 = int(((majority['Clinical56'] == 1) & (majority['Clinical55'] == 0)).sum())
    b10 = int(((majority['Clinical56'] == 0) & (majority['Clinical55'] == 1)).sum())
    n_disc = b01 + b10
    p_major = stats.binomtest(b01, n_disc, 0.5).pvalue if n_disc > 0 else 1.0
    records.append({'scope': 'patient_majority_vote', 'b01_C56only': b01,
                    'b10_C55only': b10, 'mcnemar_p': p_major})
    df = pd.DataFrame(records)
    f = os.path.join(out_dir, 'mcnemar_C56_vs_C55_B.csv')
    df.to_csv(f, index=False, encoding='utf-8-sig')
    print(f'📊 McNemar 检验已保存: {f}（患者多数票: 56独对{b01} / 55独对{b10}, p={p_major:.4f}）')
    return df


def leave_one_out_B(data, out_dir):
    """留一法：逐一剔除 B 组患者，重算各模型 B 准确率（跨种子均值）→ 范围。"""
    d = data[(data['campaign'] == 'main') & (data['Subgroup'] == 'B (有史原发)')]
    if d.empty:
        return None
    ids = sorted(d['ID'].unique())
    rows = []
    for exp, grp_exp in d.groupby('exp_name'):
        accs_full = []
        for seed, grp in grp_exp.groupby('seed'):
            grp = grp.drop_duplicates(subset='ID', keep='first')
            accs_full.append((grp['Predicted_Label'] == grp['True_Label']).mean())
        full = np.mean(accs_full)
        loo_means = []
        for drop_id in ids:
            accs = []
            for seed, grp in grp_exp.groupby('seed'):
                grp = grp.drop_duplicates(subset='ID', keep='first')
                grp2 = grp[grp['ID'] != drop_id]
                if len(grp2):
                    accs.append((grp2['Predicted_Label'] == grp2['True_Label']).mean())
            loo_means.append(np.mean(accs))
        rows.append({
            'exp_name': exp, 'acc_full': full,
            'loo_min': min(loo_means), 'loo_max': max(loo_means),
            'loo_range': max(loo_means) - min(loo_means),
            'max_shift_patient': ids[int(np.argmin(loo_means))],
        })
    df = pd.DataFrame(rows).sort_values('exp_name')
    f = os.path.join(out_dir, 'leave_one_out_B.csv')
    df.to_csv(f, index=False, encoding='utf-8-sig')
    print(f'📊 留一法分析已保存: {f}')
    return df


def main():
    out_dir = os.path.join(C.RESULTS_ROOT, 'subgroup')
    os.makedirs(out_dir, exist_ok=True)

    data = C.load_master()
    if data.empty:
        print('❌ 暂无数据')
        return
    main_data = data[data['campaign'] == 'main']
    if main_data.empty:
        print('❌ 主重跑暂无数据')
        return

    # 亚组人数核对（与论文口径比对）
    counts = main_data.drop_duplicates('ID')['Subgroup'].value_counts()
    print('=== 亚组人数（229 例队列）===')
    print(counts.to_string())

    # 1. 亚组 B / D 专项 + A/C 对照
    subgroup_stats(main_data, 'B (有史原发)', os.path.join(out_dir, 'subgroup_B_analysis.csv'))
    subgroup_stats(main_data, 'D (有史转移)', os.path.join(out_dir, 'subgroup_D_analysis.csv'))
    ac_rows = []
    for label in ['A (无史原发)', 'C (无史转移)']:
        df = subgroup_stats(main_data, label, os.path.join(out_dir, f'subgroup_{label[0]}_analysis.csv'))
        if df is not None:
            ac_rows.append(df)
    # 2. McNemar（B 组，C56 vs C55）
    mcnemar_B(main_data, out_dir)
    # 3. 留一法（B 组）
    leave_one_out_B(main_data, out_dir)

    print(f'\n✅ 结果已保存至: {out_dir}')


if __name__ == '__main__':
    main()