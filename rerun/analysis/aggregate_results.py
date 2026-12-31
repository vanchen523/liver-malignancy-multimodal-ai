#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""主重跑汇总：13 模型 × 10 种子 → 论文新表格数字 + legacy 对比 + 图。

方法学完全复用 yazu4.py（t-CI / BCa bootstrap / 亚组定义 / mean_roc 口径），
保证与 legacy 数字（result_all1016）严格可比。支持部分数据（自动报告完成度）。

输出（rerun/analysis/results/main/）：
  completeness_report.csv            各 (模型,种子) 折完成度
  subgroup_summary_wide.csv          模型×种子的整体及四亚组指标（yazu4 同构）
  model_aggregated_summary_enhanced.csv  按模型聚合（102 列，与 legacy 同构）
  pairwise_comparison_results_*.csv  配对比较（论文 Table 3 口径，yazu4 同构）
  legacy_vs_rerun_comparison.csv     9 个 legacy 模型的新旧对比（ΔAUC 等）
  pretrain_overlap_sensitivity.csv   预训练重叠 9 例敏感性分析（剔除后 ΔAUC）
  roc_curves_main_rerun.png          mean_roc 口径 ROC 对比图
  *_seed_distribution.png            种子分布小提琴图

用法：python3 rerun/analysis/aggregate_results.py
"""
import argparse
import csv as _csv
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import common as C  # noqa: F401  (确保 sys.path 就绪)
import yazu4

# 论文 Table 3 配对（重跑命名；yazu4 legacy 命名为 Readfilms+X）
RERUN_PAIRS = [
    ('Clinical5', 'rf+5'),
    ('Clinical51', 'rf+51'),
    ('Clinical55', 'rf+55'),
    ('Clinical56', 'rf+56'),
]


def legacy_comparison(summary, out_dir):
    """9 个 legacy 模型：重跑 vs legacy 的 ΔAUC/ΔAccuracy 对比表。"""
    legacy_path = os.path.join(C.WORKSPACE, 'result_all1016',
                               'model_aggregated_summary_enhanced.csv')
    if not os.path.exists(legacy_path):
        print(f'⚠️ 未找到 legacy 汇总: {legacy_path}，跳过对比')
        return None
    legacy = pd.read_csv(legacy_path, encoding='utf-8-sig')
    leg_by_name = {r['exp_name']: r for _, r in legacy.iterrows()}

    rows = []
    for _, r in summary.groupby('exp_name').size().reset_index(name='n').iterrows():
        exp = r['exp_name']
        leg_name = C.NAME_MAP_TO_LEGACY.get(exp)
        sub = summary[summary['exp_name'] == exp]
        row = {'rerun_model': exp, 'legacy_model': leg_name or '(新模型)',
               'n_seeds_rerun': len(sub),
               'AUC_rerun_mean': sub['AUC'].mean(),
               'AUC_rerun_std': sub['AUC'].std(ddof=1),
               'Accuracy_rerun_mean': sub['Accuracy'].mean(),
               'B_rerun_mean': sub['B'].mean()}
        if leg_name and leg_name in leg_by_name:
            lr = leg_by_name[leg_name]
            row.update({
                'n_seeds_legacy': int(lr['n_seeds']),
                'AUC_legacy_mean': lr['AUC_mean'],
                'AUC_legacy_std': lr['AUC_std'],
                'delta_AUC': sub['AUC'].mean() - lr['AUC_mean'],
                'AUC_legacy_ci': f"({lr['AUC_ci_lower']:.4f}, {lr['AUC_ci_upper']:.4f})",
                'Accuracy_legacy_mean': lr['Accuracy_mean'],
                'delta_Accuracy': sub['Accuracy'].mean() - lr['Accuracy_mean'],
                'B_legacy_mean': lr.get('B_mean', np.nan),
            })
        rows.append(row)
    comp = pd.DataFrame(rows).sort_values('rerun_model').reset_index(drop=True)
    comp_file = os.path.join(out_dir, 'legacy_vs_rerun_comparison.csv')
    comp.to_csv(comp_file, index=False, encoding='utf-8-sig')
    print(f'📊 legacy 对比表已保存: {comp_file}')
    return comp


def make_figures(data, summary, out_dir):
    """ROC（mean_roc 口径）+ 种子分布小提琴图，风格与 legacy 一致。"""
    main_data = data[data['campaign'] == 'main']
    if main_data.empty:
        return
    # ROC：与汇总表 AUC_mean 同口径
    try:
        yazu4.plot_roc_curves(main_data, out_dir, summary_df=summary,
                              mode='mean_roc',
                              save_name='roc_curves_main_rerun.png')
    except Exception as e:  # noqa: BLE001
        print(f'⚠️ ROC 图绘制失败: {e}')
    # 小提琴图（需要 seaborn；缺失则跳过）
    try:
        agg = pd.read_csv(os.path.join(out_dir, 'model_aggregated_summary_enhanced.csv'),
                          encoding='utf-8-sig')
        for name in ['AUC', 'Accuracy', 'Sensitivity', 'B']:
            if name not in summary.columns:
                continue
            try:
                yazu4.plot_seed_distribution(summary, agg, name=name)
                out_png = os.path.join(out_dir, f'{name}_seed_distribution.png')
                import matplotlib.pyplot as plt
                plt.savefig(out_png, dpi=300, bbox_inches='tight')
                plt.close()
                print(f'🖼️ 已保存: {out_png}')
            except Exception as e:  # noqa: BLE001
                print(f'⚠️ {name} 小提琴图跳过: {e}')
    except Exception as e:  # noqa: BLE001
        print(f'⚠️ 小提琴图整体跳过: {e}')


def pretrain_overlap_sensitivity(data, out_dir):
    """预训练重叠敏感性分析（R2-其4 补充）。

    背景：id_label_unlabeled.csv（950 例预训练）与标注队列有 9 个患者 ID 重叠，
    且这 9 例的 CT 确实存在于预训练数据根目录（ct_data/unlabeled_ct）——即
    SimCLR 编码器在自监督预训练中见过这 9 例的 CT（未使用诊断标签）。
    本分析剔除这 9 例后重算各模型逐种子 OOF AUC，验证结论不依赖重叠患者。
    """
    unl_path = os.path.join(C.WORKSPACE, 'id_label_unlabeled.csv')
    lab_path = os.path.join(C.WORKSPACE, 'id_label_55.csv')
    if not (os.path.exists(unl_path) and os.path.exists(lab_path)):
        print('⚠️ 预训练重叠核查跳过（CSV 缺失）')
        return None

    def _ids(path):
        for enc in ('utf-8', 'gbk'):
            try:
                with open(path, encoding=enc) as f:
                    rows = list(_csv.reader(f))
                return {r[0].strip() for r in rows[1:] if r and r[0].strip()}
            except UnicodeDecodeError:
                continue
        return set()

    overlap = sorted(_ids(unl_path) & _ids(lab_path))
    main_data = data[data['campaign'] == 'main']
    rows = []
    for exp, grp in main_data.groupby('exp_name'):
        full_aucs, excl_aucs = [], []
        for _, gseed in grp.groupby('seed'):
            gseed = gseed.drop_duplicates('ID', keep='first')
            y, p = gseed['True_Label'].values, gseed['Probability'].values
            if len(np.unique(y)) > 1:
                full_aucs.append(roc_auc_score(y, p))
            gx = gseed[~gseed['ID'].isin(overlap)]
            yx, px = gx['True_Label'].values, gx['Probability'].values
            if len(np.unique(yx)) > 1:
                excl_aucs.append(roc_auc_score(yx, px))
        rows.append({
            'exp_name': exp, 'n_seeds': len(full_aucs),
            'n_overlap_excluded': len(overlap),
            'auc_full': float(np.mean(full_aucs)) if full_aucs else np.nan,
            'auc_excl_overlap': float(np.mean(excl_aucs)) if excl_aucs else np.nan,
            'delta_auc': (float(np.mean(excl_aucs)) - float(np.mean(full_aucs))
                          if full_aucs and excl_aucs else np.nan),
        })
    df = pd.DataFrame(rows).sort_values('exp_name')
    f = os.path.join(out_dir, 'pretrain_overlap_sensitivity.csv')
    df.to_csv(f, index=False, encoding='utf-8-sig')
    print(f'📊 预训练重叠敏感性分析已保存: {f}'
          f'（重叠 {len(overlap)} 例: {", ".join(overlap[:3])} 等）')
    return df


def main():
    ap = argparse.ArgumentParser(description='主重跑汇总')
    ap.add_argument('--log_root', default=C.LOG_ROOT)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    out_dir = args.out or os.path.join(C.RESULTS_ROOT, 'main')
    os.makedirs(out_dir, exist_ok=True)

    data = C.load_master(args.log_root)
    if data.empty:
        print('❌ 未找到任何折预测数据（rerun/logs 为空？）')
        return
    print(f'📂 扫描到 {len(C.scan_fold_dirs(args.log_root))} 个已完成折，'
          f'{len(data)} 行预测记录')

    # 1. 完成度报告
    rep = C.completeness_report(data)
    rep.to_csv(os.path.join(out_dir, 'completeness_report.csv'), index=False)
    n_complete = rep['complete'].sum()
    print(f'\n=== 完成度 ===')
    print(f'期望组合 {len(rep)} 个，完整 {n_complete} 个，部分/缺失 {len(rep)-n_complete} 个')
    partial = rep[~rep['complete']]
    if not partial.empty:
        print('未完成组合（前20）:')
        print(partial.head(20).to_string(index=False))

    # 2. 主重跑宽表 + 聚合（yazu4 方法学）
    main_data = data[data['campaign'] == 'main']
    if main_data.empty:
        print('❌ 主重跑（campaign=main）暂无数据')
        return
    summary = C.per_seed_summary(main_data, campaign='main')
    wide_file = os.path.join(out_dir, 'subgroup_summary_wide.csv')
    summary.to_csv(wide_file, index=False, encoding='utf-8-sig')
    print(f'\n📄 宽表已保存: {wide_file}（{len(summary)} 个 模型×种子 组合）')

    agg = yazu4.aggregate_model_summary_enhanced(summary, out_dir)

    # 3. legacy 对比
    legacy_comparison(summary, out_dir)

    # 3b. 配对比较（论文 Table 3 口径，yazu4 同构）
    try:
        yazu4.pairwise_compare_and_save(summary, RERUN_PAIRS, out_dir)
    except Exception as e:  # noqa: BLE001
        print(f'⚠️ 配对比较失败: {e}')

    # 3c. 预训练重叠敏感性分析（R2-其4）
    try:
        pretrain_overlap_sensitivity(data, out_dir)
    except Exception as e:  # noqa: BLE001
        print(f'⚠️ 预训练重叠敏感性分析失败: {e}')

    # 4. 图
    make_figures(data, summary, out_dir)

    # 5. 控制台预览（关键指标）
    print('\n=== 重跑主结果预览（AUC / Accuracy / B组准确率）===')
    prev = agg[['exp_name', 'n_seeds', 'AUC_mean', 'AUC_std', 'AUC_ci_lower',
                'AUC_ci_upper', 'Accuracy_mean', 'B_mean', 'B_std']].copy()
    for c in ['AUC_mean', 'AUC_std', 'Accuracy_mean', 'B_mean', 'B_std']:
        prev[c] = prev[c].round(4)
    prev['AUC_ci'] = prev.apply(
        lambda r: f"({r['AUC_ci_lower']:.4f}, {r['AUC_ci_upper']:.4f})", axis=1)
    print(prev.drop(columns=['AUC_ci_lower', 'AUC_ci_upper']).to_string(index=False))
    print(f'\n✅ 全部结果已保存至: {out_dir}')


if __name__ == '__main__':
    main()