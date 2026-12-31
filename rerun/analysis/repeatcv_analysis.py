#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重复CV分析（回应 R2-重3 / R1-3：患者/分区层面变异性）。

9 个原模型 × 20 个划分种子 × 固定训练种子 2026：
  1. 每划分 OOF 指标 → 每模型跨 20 划分的 mean±SD、t-CI、BCa bootstrap CI
  2. 配对 ΔAUC 检验（同一划分上两模型配对；Shapiro 引导 t 检验或 Wilcoxon）
  3. 患者层面一致性：每患者在 20 个划分中被正确预测的比例分布
     （回答"结果是否被少数患者/个别划分驱动"）

输出（rerun/analysis/results/repeatcv/）：
  per_split_wide.csv                 模型×划分 宽表
  model_aggregated_summary_enhanced.csv  跨划分聚合（yazu4 同构）
  paired_diff_tests.csv              配对 Δ 检验结果
  patient_consistency.csv            患者层面正确率分布
  auc_by_split_violin.png            跨划分 AUC 分布图

用法：python3 rerun/analysis/repeatcv_analysis.py
"""
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

import common as C
import yazu4

# 重点配对（同一划分上配对比较）
MODEL_PAIRS = [
    # 论文 Table 3 配对（临床 vs 对应融合，yazu4 同口径）
    ('Clinical5', 'rf+5'),
    ('Clinical51', 'rf+51'),
    ('Clinical55', 'rf+55'),
    ('Clinical56', 'rf+56'),
    # 病史特征效应
    ('Clinical56', 'Clinical55'),   # 二值化病史 vs 原始55维（论文核心对比）
    ('Clinical51', 'Clinical5'),
    # 影像贡献
    ('rf+51', 'rf'),                # 影像+病史 vs 纯影像
    ('rf+56', 'rf'),
    ('rf+55', 'rf'),
]


def paired_diff_tests(summary, out_dir):
    """跨划分配对 Δ 检验。summary 的 seed 列 = split_seed。"""
    records = []
    for ma, mb in MODEL_PAIRS:
        a = summary[summary['exp_name'] == ma].set_index('seed')
        b = summary[summary['exp_name'] == mb].set_index('seed')
        common_splits = sorted(set(a.index) & set(b.index))
        if len(common_splits) < 2:
            print(f'⚠️ 跳过 {ma} vs {mb}：共同划分不足')
            continue
        for metric in ['AUC', 'Accuracy', 'B']:
            if metric not in a.columns:
                continue
            va = a.loc[common_splits, metric].values.astype(float)
            vb = b.loc[common_splits, metric].values.astype(float)
            keep = ~(np.isnan(va) | np.isnan(vb))
            va, vb = va[keep], vb[keep]
            n = len(va)
            if n < 2:
                continue
            diff = va - vb
            shapiro_p = stats.shapiro(diff)[1] if n >= 3 else 0.0
            if shapiro_p > 0.05:
                test_name = 'paired_t'
                stat, p = stats.ttest_rel(va, vb)
            else:
                test_name = 'wilcoxon'
                try:
                    stat, p = stats.wilcoxon(va, vb, mode='exact' if n < 20 else 'approx')
                except TypeError:
                    stat, p = stats.wilcoxon(va, vb)
            # Δ 的 bootstrap CI（划分层面：重采样 20 个划分，回答"跨分区稳定性"；
            # 患者层面 CI 见 patient_boot_auc → patient_boot_ci.csv）
            try:
                res = stats.bootstrap((diff,), np.mean, confidence_level=0.95,
                                      n_resamples=2000, method='BCa', random_state=42)
                ci_lo, ci_hi = res.confidence_interval.low, res.confidence_interval.high
            except Exception:  # noqa: BLE001
                rng = np.random.default_rng(42)
                bs = [np.mean(rng.choice(diff, size=n, replace=True)) for _ in range(2000)]
                ci_lo, ci_hi = np.quantile(bs, [0.025, 0.975])
            records.append({
                'Model_A': ma, 'Model_B': mb, 'Metric': metric, 'N_splits': n,
                'A_mean': va.mean(), 'B_mean': vb.mean(),
                'Mean_Diff': diff.mean(), 'Diff_CI_lower': ci_lo, 'Diff_CI_upper': ci_hi,
                'Shapiro_p': shapiro_p, 'Test': test_name,
                'Statistic': stat, 'p_value': p,
                'Significant_0.05': 'Yes' if p < 0.05 else 'No',
            })
    df = pd.DataFrame(records)
    if not df.empty:
        f = os.path.join(out_dir, 'paired_diff_tests.csv')
        df.to_csv(f, index=False, encoding='utf-8-sig')
        print(f'📊 配对检验结果已保存: {f}')
    return df


def patient_consistency(data, out_dir):
    """患者层面一致性：每模型下，每患者在 20 个划分中被正确预测的比例。"""
    rc = data[data['campaign'] == 'repeatcv'].copy()
    if rc.empty:
        return None
    # 每 (模型, 划分, 患者) 是否正确
    rc['correct'] = (rc['Predicted_Label'] == rc['True_Label']).astype(int)
    piv = rc.groupby(['exp_name', 'ID'])['correct'].agg(['mean', 'count'])
    piv = piv[piv['count'] >= 10]  # 至少覆盖一半划分
    rows = []
    for exp, grp in piv.groupby('exp_name'):
        m = grp['mean']
        rows.append({
            'exp_name': exp, 'n_patients': len(grp),
            'patient_correct_rate_mean': m.mean(),
            'patient_correct_rate_p10': m.quantile(0.10),
            'patient_correct_rate_median': m.median(),
            'patient_correct_rate_p90': m.quantile(0.90),
            'frac_patients_below_50pct': (m < 0.5).mean(),
            'frac_patients_above_90pct': (m > 0.9).mean(),
        })
    df = pd.DataFrame(rows).sort_values('exp_name')
    f = os.path.join(out_dir, 'patient_consistency.csv')
    df.to_csv(f, index=False, encoding='utf-8-sig')
    print(f'📊 患者层面一致性已保存: {f}')
    return df


def patient_boot_auc(data, out_dir, n_boot=1000):
    """患者层面 bootstrap CI（回应 R1-3"患者层面性能不确定性"）。

    重采样 229 名患者（有放回）→ 每个划分重算 AUC（或配对 ΔAUC）→ 跨划分取均值
    → bootstrap 分布 → 95% CI。与 paired_diff_tests 的划分层面 CI（重采样 20 个
    划分，回答"跨分区稳定性"）互补：本函数回答"换一批患者结论是否稳定"。
    """
    rc = data[data['campaign'] == 'repeatcv'].copy()
    if rc.empty:
        return None
    ids = sorted(rc['ID'].unique())
    id_idx = {p: i for i, p in enumerate(ids)}
    n_ids = len(ids)
    label_arr = np.zeros(n_ids, dtype=int)
    for _, r in rc.drop_duplicates('ID').iterrows():
        label_arr[id_idx[r['ID']]] = int(r['True_Label'])
    # probs[(exp, split)] = 按患者对齐的概率向量（缺失为 NaN）
    probs = {}
    for (exp, ss), grp in rc.groupby(['exp_name', 'split_seed']):
        arr = np.full(n_ids, np.nan)
        for _, r in grp.drop_duplicates('ID', keep='first').iterrows():
            arr[id_idx[r['ID']]] = float(r['Probability'])
        probs[(exp, ss)] = arr
    splits = sorted(rc['split_seed'].unique())
    rng = np.random.default_rng(42)
    rows = []

    def _auc_or_nan(y, s):
        ok = ~np.isnan(s)
        if ok.sum() < 2 or len(np.unique(y[ok])) < 2:
            return np.nan
        return roc_auc_score(y[ok], s[ok])

    # 1) 单模型：患者层面 AUC CI
    for exp in sorted(rc['exp_name'].unique()):
        common = [s for s in splits if (exp, s) in probs]
        if len(common) < 2:
            continue
        mats = [probs[(exp, s)] for s in common]
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, n_ids, n_ids)
            y_b = label_arr[idx]
            aucs = [_auc_or_nan(y_b, m[idx]) for m in mats]
            aucs = [a for a in aucs if not np.isnan(a)]
            if aucs:
                boots.append(np.mean(aucs))
        if len(boots) >= 100:
            lo, hi = np.quantile(boots, [0.025, 0.975])
            rows.append({'scope': f'model:{exp}', 'metric': 'AUC',
                         'patient_boot_lo': lo, 'patient_boot_hi': hi,
                         'n_boot': len(boots)})
    # 2) 配对：患者层面 ΔAUC CI（两模型在同一重采样患者集上计算）
    for ma, mb in MODEL_PAIRS:
        common = [s for s in splits if (ma, s) in probs and (mb, s) in probs]
        if len(common) < 2:
            continue
        mats_a = [probs[(ma, s)] for s in common]
        mats_b = [probs[(mb, s)] for s in common]
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, n_ids, n_ids)
            y_b = label_arr[idx]
            diffs = []
            for m_a, m_b in zip(mats_a, mats_b):
                a = _auc_or_nan(y_b, m_a[idx])
                b = _auc_or_nan(y_b, m_b[idx])
                if not (np.isnan(a) or np.isnan(b)):
                    diffs.append(a - b)
            if diffs:
                boots.append(np.mean(diffs))
        if len(boots) >= 100:
            lo, hi = np.quantile(boots, [0.025, 0.975])
            rows.append({'scope': f'pair:{ma}_vs_{mb}', 'metric': 'Delta_AUC',
                         'patient_boot_lo': lo, 'patient_boot_hi': hi,
                         'n_boot': len(boots)})
    df = pd.DataFrame(rows)
    if not df.empty:
        f = os.path.join(out_dir, 'patient_boot_ci.csv')
        df.to_csv(f, index=False, encoding='utf-8-sig')
        print(f'📊 患者层面 bootstrap CI 已保存: {f}（{len(df)} 行）')
    return df


def main():
    out_dir = os.path.join(C.RESULTS_ROOT, 'repeatcv')
    os.makedirs(out_dir, exist_ok=True)

    data = C.load_master()
    rc = data[data['campaign'] == 'repeatcv'] if not data.empty else data
    if rc.empty:
        print('❌ 重复CV（campaign=repeatcv）暂无数据')
        return
    print(f'📂 重复CV数据: {rc["exp_name"].nunique()} 模型 × '
          f'{rc["split_seed"].nunique()} 划分')

    # 1. 宽表（seed 列 = split_seed）+ 聚合
    summary = C.per_seed_summary(rc, campaign='repeatcv')
    summary.to_csv(os.path.join(out_dir, 'per_split_wide.csv'),
                   index=False, encoding='utf-8-sig')
    agg = yazu4.aggregate_model_summary_enhanced(summary, out_dir)

    # 2. 配对检验
    paired_diff_tests(summary, out_dir)

    # 3. 患者层面一致性
    patient_consistency(rc, out_dir)

    # 3b. 患者层面 bootstrap CI（R1-3：与划分层面 CI 互补）
    patient_boot_auc(data, out_dir)

    # 4. 跨划分 AUC 分布图
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        order = [m for m in rc['exp_name'].unique()]
        plt.figure(figsize=(12, 6))
        plt.boxplot([summary[summary['exp_name'] == e]['AUC'].dropna().values
                     for e in order], labels=order)
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('OOF AUC (per split)')
        plt.title('Repeated CV: AUC distribution across 20 splits')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        out_png = os.path.join(out_dir, 'auc_by_split_violin.png')
        plt.savefig(out_png, dpi=300)
        plt.close()
        print(f'🖼️ 已保存: {out_png}')
    except Exception as e:  # noqa: BLE001
        print(f'⚠️ 绘图跳过: {e}')

    # 5. 预览
    print('\n=== 重复CV预览（跨20划分）===')
    prev = agg[['exp_name', 'n_seeds', 'AUC_mean', 'AUC_std',
                'AUC_ci_lower', 'AUC_ci_upper']].copy()
    prev['AUC_ci'] = prev.apply(
        lambda r: f"({r['AUC_ci_lower']:.4f}, {r['AUC_ci_upper']:.4f})", axis=1)
    print(prev.drop(columns=['AUC_ci_lower', 'AUC_ci_upper']).round(4).to_string(index=False))
    print(f'\n✅ 结果已保存至: {out_dir}')


if __name__ == '__main__':
    main()