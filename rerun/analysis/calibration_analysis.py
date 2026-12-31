#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校准分析（回应 R2-重8：补充校准指标，回应"概率是否可信"）。

对主重跑每模型每种子（229 例 OOF 预测）：
  - Brier score（越低越好，0=完美）
  - ECE（期望校准误差，10 个等宽概率箱）
  - 校准斜率/截距：logistic 再校准 label ~ logit(p)，
    完美校准 = 斜率 1.0 / 截距 0.0
  - 跨种子 mean±SD + t-CI
另附"跨种子合并概率"口径（每患者 10 种子平均概率）作补充。

输出（rerun/analysis/results/calibration/）：
  calibration_per_seed.csv / calibration_summary.csv / calibration_pooled.csv

用法：python3 rerun/analysis/analysis_calibration.py
"""
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

import common as C


def ece(y_true, y_prob, n_bins=10):
    """期望校准误差（等宽箱，按箱内样本数加权）。"""
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    ece_val, total = 0.0, len(y_true)
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        acc = y_true[m].mean()
        conf = y_prob[m].mean()
        ece_val += (m.sum() / total) * abs(acc - conf)
    return ece_val


def calibration_slope_intercept(y_true, y_prob, eps=1e-6):
    """logistic 再校准：label ~ logit(p)。返回 (slope, intercept)。"""
    p = np.clip(y_prob, eps, 1 - eps)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    try:
        try:
            lr = LogisticRegression(penalty=None, solver='lbfgs', max_iter=1000)
        except TypeError:  # 旧版 sklearn 用字符串 'none'
            lr = LogisticRegression(penalty='none', solver='lbfgs', max_iter=1000)
        lr.fit(logit, y_true)
        return float(lr.coef_[0][0]), float(lr.intercept_[0])
    except Exception:  # noqa: BLE001
        return np.nan, np.nan


def metrics_for(y_true, y_pred, y_prob):
    return {
        'Brier': brier_score_loss(y_true, y_prob),
        'ECE': ece(y_true, y_prob),
        'cal_slope': calibration_slope_intercept(y_true, y_prob)[0],
        'cal_intercept': calibration_slope_intercept(y_true, y_prob)[1],
    }


def summarize(vals_by_seed, metric):
    vals = np.array([v for v in vals_by_seed if not np.isnan(v)], dtype=float)
    n = len(vals)
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan, 0
    mean = vals.mean()
    std = vals.std(ddof=1) if n > 1 else np.nan
    if n > 1:
        margin = stats.t.ppf(0.975, df=n - 1) * std / np.sqrt(n)
        return mean, std, mean - margin, mean + margin, n
    return mean, std, np.nan, np.nan, n


def main():
    out_dir = os.path.join(C.RESULTS_ROOT, 'calibration')
    os.makedirs(out_dir, exist_ok=True)

    data = C.load_master()
    if data.empty:
        print('❌ 暂无数据')
        return
    main_data = data[data['campaign'] == 'main']
    if main_data.empty:
        print('❌ 主重跑暂无数据')
        return

    per_seed_rows = []
    for (exp, seed), grp in main_data.groupby(['exp_name', 'seed']):
        grp = grp.drop_duplicates(subset='ID', keep='first')
        y_true = grp['True_Label'].values.astype(int)
        y_prob = grp['Probability'].values.astype(float)
        y_pred = grp['Predicted_Label'].values.astype(int)
        mask = ~np.isnan(y_prob)
        m = metrics_for(y_true[mask], y_pred[mask], y_prob[mask])
        per_seed_rows.append({'exp_name': exp, 'seed': seed, **m})
    per_seed = pd.DataFrame(per_seed_rows)
    per_seed.to_csv(os.path.join(out_dir, 'calibration_per_seed.csv'),
                    index=False, encoding='utf-8-sig')

    # 跨种子汇总
    summary_rows = []
    for exp, grp in per_seed.groupby('exp_name'):
        row = {'exp_name': exp, 'n_seeds': len(grp)}
        for metric in ['Brier', 'ECE', 'cal_slope', 'cal_intercept']:
            mean, std, lo, hi, n = summarize(grp[metric].values, metric)
            row[f'{metric}_mean'] = mean
            row[f'{metric}_std'] = std
            row[f'{metric}_ci_lower'] = lo
            row[f'{metric}_ci_upper'] = hi
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values('exp_name')
    summary.to_csv(os.path.join(out_dir, 'calibration_summary.csv'),
                   index=False, encoding='utf-8-sig')

    # 跨种子合并概率口径（补充）
    pooled_rows = []
    for exp, grp_exp in main_data.groupby('exp_name'):
        mean_prob = grp_exp.groupby('ID')['Probability'].mean()
        labels = grp_exp.groupby('ID')['True_Label'].first()
        df = pd.DataFrame({'prob': mean_prob, 'label': labels}).dropna()
        y_true = df['label'].values.astype(int)
        y_prob = df['prob'].values.astype(float)
        y_pred = (y_prob >= 0.5).astype(int)
        m = metrics_for(y_true, y_pred, y_prob)
        pooled_rows.append({'exp_name': exp, **m})
    pd.DataFrame(pooled_rows).to_csv(os.path.join(out_dir, 'calibration_pooled.csv'),
                                     index=False, encoding='utf-8-sig')

    # 预览
    print('=== 校准汇总（跨种子）===')
    prev = summary[['exp_name', 'Brier_mean', 'ECE_mean',
                    'cal_slope_mean', 'cal_intercept_mean']].copy()
    print(prev.round(4).to_string(index=False))
    print(f'\n✅ 结果已保存至: {out_dir}')
    print('   解读: Brier/ECE 越低越好; cal_slope→1, cal_intercept→0 为完美校准')


if __name__ == '__main__':
    main()