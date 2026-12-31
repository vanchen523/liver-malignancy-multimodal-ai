# -*- coding: utf-8 -*-
import os
import re
import csv
import pandas as pd
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, roc_auc_score,
                             recall_score, f1_score, precision_score,
                             roc_curve, auc)
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# scipy.stats.bootstrap 安全导入(旧版本可能没有)
try:
    from scipy.stats import bootstrap as sp_bootstrap
except ImportError:
    sp_bootstrap = None

# ==================== 全局绘图风格(问题3:加大字体) ====================
plt.rcParams.update({
    'font.size': 14,
    'axes.labelsize': 17,
    'axes.titlesize': 17,
    'xtick.labelsize': 15,
    'ytick.labelsize': 15,
    'legend.fontsize': 13,
})

# ==================== 配置区域 ====================
LOG_DIRS = [os.environ.get('CAMPAIGN_LOG_DIR', os.path.join('logs30seed920'))]
OUTPUT_DIR = os.environ.get('RESULTS_OUT_DIR', os.path.join('result_all1016_strata'))

# ---- 问题1:过程文件开关 ----
SAVE_DETAILS = False          # True/False:是否导出 B/C 组逐样本明细
DETAILS_MERGED = True         # True:只导出 1 个合并文件;False:按 模型×seed 分文件(不推荐)

# ---- 问题2:ROC 口径 ----
# 'mean_roc'   : 逐 seed 各算 ROC 再平均 → 图内 AUC == 汇总表 AUC_mean(推荐)
# 'pooled_prob': 原写法(先跨 seed 平均概率再算 AUC) → 集成概率 AUC,天然不等于 mean(AUC)
ROC_MODE = 'mean_roc'
ROC_GROUPS = [
    ["Clinical5", "Readfilms+5"],
    ["Clinical51", "Readfilms+51"],
    ["Clinical55", "Readfilms+55"],
    ["Clinical56", "Readfilms+56"],
    ["Clinical5", "Clinical51", "Clinical55", "Clinical56"],
    ["Readfilms+5", "Readfilms+51", "Readfilms+55", "Readfilms+56", "Readfilms"],
    None,  # None = 全部模型
]

# ==================== 配对比较配置 ====================
MODEL_PAIRS = [
    ("Clinical5", "Readfilms+5"),
    ("Clinical51", "Readfilms+51"),
    ("Clinical55", "Readfilms+55"),
    ("Clinical56", "Readfilms+56"),
]
PAIR_METRICS = [('AUC', 'pairwise_comparison_results_AUC.csv'),
                ('B',   'pairwise_comparison_results_B.csv')]

# ==================== 亚组成员（已去标识） ====================
# 亚组按标准定义（见稿件 Methods）：
#   A: 肝原发恶性肿瘤，无肝外肿瘤史（yuanfa == 0）    n = 121
#   B: 肝原发恶性肿瘤，有肝外肿瘤史（yuanfa == 1）    n = 13
#   C: 肝转移性恶性肿瘤，无肝外肿瘤史（yuanfa == 0）  n = 35
#   D: 肝转移性恶性肿瘤，有肝外肿瘤史（yuanfa == 1）  n = 60
#
# ID 级成员名单随伦理与隐私要求【不随本仓库分发】。两种使用方式：
#   1) 提供含 'id,subgroup' 两列的 CSV，并设置环境变量 SUBGROUP_CSV
#      （或修改下方 SUBGROUP_CSV 默认值）；
#   2) 亚组标准本身已在稿件 Methods 完整描述，可据此在私有数据字典中重建。
SUBGROUP_CSV = os.environ.get('SUBGROUP_CSV', os.path.join('data', 'subgroup_ids.csv'))


def _load_groups(csv_path=SUBGROUP_CSV):
    groups = {'A': [], 'B': [], 'C': [], 'D': []}
    if not csv_path or not os.path.exists(csv_path):
        return groups
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            g = str(row.get('subgroup', '')).strip().upper()
            if g in groups:
                groups[g].append(str(row['id']).strip())
    return groups


_GROUPS = _load_groups()
GROUP_A = _GROUPS['A']
GROUP_B = _GROUPS['B']
GROUP_C = _GROUPS['C']
GROUP_D = _GROUPS['D']


def parse_dirname(dirname):
    pattern = r'^(.+)_(\d{8}_\d{6})_trial(\d+)_seed(\d+)_fold(\d+)_epoch(\d+)_valacc([\d.]+)$'
    match = re.match(pattern, dirname)
    if match:
        return match.group(1), int(match.group(4)), int(match.group(5)), float(match.group(7))
    return None, None, None, None


def clean_numeric_col(series):
    return pd.to_numeric(series.astype(str).str.lstrip("'").str.strip(), errors='coerce')


def compute_metrics(df_sub, group_name=''):
    y_true = df_sub['True_Label'].values
    y_pred = df_sub['Predicted_Label'].values
    y_prob = df_sub['Probability'].values if 'Probability' in df_sub else None
    n = len(y_true)
    if n == 0:
        return {'Accuracy': np.nan, 'Sensitivity': np.nan, 'Specificity': np.nan,
                'AUC': np.nan, 'F1': np.nan, 'Precision': np.nan}
    acc = accuracy_score(y_true, y_pred)
    sens = spec = np.nan
    unique_labels = np.unique(y_true)
    if POS_LABEL in unique_labels:
        sens = recall_score(y_true, y_pred, pos_label=POS_LABEL)
    if NEG_LABEL in unique_labels:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[NEG_LABEL, POS_LABEL]).ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    auc_val = np.nan
    if y_prob is not None and len(unique_labels) > 1:
        try:
            mask = ~np.isnan(y_prob)
            if mask.sum() > 0 and np.unique(y_true[mask]).size > 1:
                auc_val = roc_auc_score(y_true[mask], y_prob[mask])
        except Exception:
            pass
    f1 = precision = np.nan
    if POS_LABEL in unique_labels:
        try:
            f1 = f1_score(y_true, y_pred, pos_label=POS_LABEL)
        except Exception:
            pass
        try:
            precision = precision_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=np.nan)
        except Exception:
            pass
    return {'Accuracy': acc, 'Sensitivity': sens, 'Specificity': spec,
            'AUC': auc_val, 'F1': f1, 'Precision': precision}


def bootstrap_ci(data, statistic=np.mean, n_bootstrap=2000, alpha=0.95, method='percentile'):
    """非参数 Bootstrap 百分位区间(旧版 scipy 后备方案)。"""
    n = len(data)
    stats_arr = np.zeros(n_bootstrap)
    rng = np.random.default_rng(42)
    for i in range(n_bootstrap):
        stats_arr[i] = statistic(rng.choice(data, size=n, replace=True))
    lower, upper = (1 - alpha) / 2, (1 + alpha) / 2
    return np.quantile(stats_arr, [lower, upper])


def aggregate_model_summary_enhanced(summary_df, output_dir, bootstrap_size=2000, add_format_str=True):
    """对每个指标计算 t-CI / Bootstrap 均值 CI / Bootstrap 中位数 CI,并生成格式化字符串列。"""
    value_cols = [c for c in summary_df.columns if c not in ['exp_name', 'seed']]
    agg_list = []
    for exp, grp in summary_df.groupby('exp_name'):
        row = {'exp_name': exp, 'n_seeds': len(grp)}
        for col in value_cols:
            vals = grp[col].dropna().values
            n = len(vals)

            # ========= 原始 t 区间 =========
            mean = np.mean(vals) if n > 0 else np.nan
            std = np.std(vals, ddof=1) if n > 1 else np.nan
            se = std / np.sqrt(n) if n > 1 else np.nan
            ci_lower = ci_upper = np.nan
            if n > 1 and not np.isnan(se) and not np.isnan(mean):
                margin = stats.t.ppf(0.975, df=n - 1) * se
                ci_lower, ci_upper = mean - margin, mean + margin
            row[f'{col}_mean'], row[f'{col}_std'] = mean, std
            row[f'{col}_ci_lower'], row[f'{col}_ci_upper'] = ci_lower, ci_upper

            # ========= Bootstrap 均值区间 =========
            boot_mean_lower = boot_mean_upper = np.nan
            if n > 1:
                if sp_bootstrap is not None:
                    try:
                        res = sp_bootstrap((vals,), np.mean, confidence_level=0.95,
                                           n_resamples=bootstrap_size, method='BCa',
                                           random_state=42)
                        boot_mean_lower, boot_mean_upper = res.confidence_interval.low, res.confidence_interval.high
                    except Exception:
                        boot_mean_lower, boot_mean_upper = bootstrap_ci(vals, np.mean, bootstrap_size)
                else:
                    boot_mean_lower, boot_mean_upper = bootstrap_ci(vals, np.mean, bootstrap_size)
            row[f'{col}_boot_mean_lower'], row[f'{col}_boot_mean_upper'] = boot_mean_lower, boot_mean_upper

            # ========= 中位数 + Bootstrap 中位数区间 =========
            median = np.median(vals) if n > 0 else np.nan
            boot_median_lower = boot_median_upper = np.nan
            if n > 1:
                if sp_bootstrap is not None:
                    try:
                        res = sp_bootstrap((vals,), np.median, confidence_level=0.95,
                                           n_resamples=bootstrap_size, method='BCa',
                                           random_state=42)
                        boot_median_lower, boot_median_upper = res.confidence_interval.low, res.confidence_interval.high
                    except Exception:
                        boot_median_lower, boot_median_upper = bootstrap_ci(vals, np.median, bootstrap_size)
                else:
                    boot_median_lower, boot_median_upper = bootstrap_ci(vals, np.median, bootstrap_size)
            row[f'{col}_median'] = median
            row[f'{col}_boot_median_lower'], row[f'{col}_boot_median_upper'] = boot_median_lower, boot_median_upper

            # ========= 格式化列(均值±标准差 (95% t-CI),百分比) =========
            if add_format_str:
                pct_mean = mean * 100 if not np.isnan(mean) else np.nan
                pct_std = std * 100 if not np.isnan(std) else np.nan
                pct_lo = ci_lower * 100 if not np.isnan(ci_lower) else np.nan
                pct_up = ci_upper * 100 if not np.isnan(ci_upper) else np.nan
                if not any(np.isnan(v) for v in [pct_mean, pct_std, pct_lo, pct_up]):
                    row[f'{col}_formatted'] = f"{pct_mean:.2f}%±{pct_std:.2f}% ({pct_lo:.2f}%-{pct_up:.2f}%)"
                else:
                    row[f'{col}_formatted'] = "N/A"
        agg_list.append(row)

    agg_df = pd.DataFrame(agg_list).sort_values('exp_name').reset_index(drop=True)
    agg_file = os.path.join(output_dir, 'model_aggregated_summary_enhanced.csv')
    agg_df.to_csv(agg_file, index=False, encoding='utf-8-sig', quoting=csv.QUOTE_MINIMAL)
    print(f"\n📊 增强版聚合摘要已保存: {agg_file}")
    return agg_df


# ==================== ROC 曲线(问题2:口径与汇总表一致) ====================
def plot_roc_curves(data_all, output_dir, model_list=None, summary_df=None,
                    mode=ROC_MODE, save_name=None):
    """
    mode='mean_roc'   : 逐 seed 各算一条 ROC,在统一 FPR 网格上平均 → 面积 == 各 seed AUC 的均值
                        因此图中标注的 AUC 与 model_aggregated_summary_enhanced.csv 的 AUC_mean 一致
    mode='pooled_prob': 先跨 seed 平均每个 ID 的概率再算一条 ROC → 集成概率 AUC(与 mean(AUC) 不同,仅作补充)
    """
    if model_list is None:
        model_list = sorted(data_all['exp_name'].unique())

    plt.figure(figsize=(8.5, 8))
    colors = plt.cm.tab10.colors
    lw = 2
    fpr_grid = np.linspace(0, 1, 201)

    for i, exp_name in enumerate(model_list):
        model_data = data_all[data_all['exp_name'] == exp_name]
        if len(model_data) == 0:
            continue
        color = colors[i % len(colors)]

        if mode == 'pooled_prob':
            prob_mean = model_data.groupby('ID')['Probability'].mean()
            labels = model_data.groupby('ID')['True_Label'].first()
            df_roc = pd.DataFrame({'Probability': prob_mean, 'True_Label': labels}).dropna()
            if df_roc['True_Label'].nunique() < 2:
                print(f"⚠️ {exp_name} 的标签单一,无法绘制 ROC 曲线,跳过")
                continue
            fpr, tpr, _ = roc_curve(df_roc['True_Label'], df_roc['Probability'])
            plt.plot(fpr, tpr, color=color, lw=lw,
                     label=f'{exp_name}  (AUC_ensemble = {auc(fpr, tpr):.3f})')
            continue

        # ---------- mean_roc:与 summary_df['AUC'] 完全同口径 ----------
        tpr_list, seed_aucs = [], []
        for seed, grp in model_data.groupby('seed'):
            grp = grp.drop_duplicates(subset='ID', keep='first')      # 与 main() 的去重逻辑保持一致
            y_true = grp['True_Label'].values
            y_prob = grp['Probability'].values
            mask = ~np.isnan(y_prob)
            if mask.sum() == 0 or np.unique(y_true[mask]).size < 2:
                continue
            fpr, tpr, _ = roc_curve(y_true[mask], y_prob[mask])
            tpr_list.append(np.interp(fpr_grid, fpr, tpr))
            seed_aucs.append(auc(fpr, tpr))

        if not tpr_list:
            print(f"⚠️ {exp_name} 无可用 seed,跳过")
            continue

        mean_tpr = np.mean(tpr_list, axis=0)
        mean_tpr[0], mean_tpr[-1] = 0.0, 1.0
        std_tpr = np.std(tpr_list, axis=0, ddof=1) if len(tpr_list) > 1 else np.zeros_like(mean_tpr)

        mean_auc = float(np.mean(seed_aucs))
        std_auc = float(np.std(seed_aucs, ddof=1)) if len(seed_aucs) > 1 else 0.0

        # 交叉校验:应与 model_aggregated_summary_enhanced.csv 的 AUC_mean 一致
        if summary_df is not None:
            ref = summary_df.loc[summary_df['exp_name'] == exp_name, 'AUC'].dropna()
            if len(ref):
                diff = abs(mean_auc - ref.mean())
                flag = "✅一致" if diff < 1e-6 else "⚠️不一致"
                print(f"🔎 {flag} | {exp_name}: 图内 AUC={mean_auc:.4f} | 汇总表 AUC_mean={ref.mean():.4f} "
                      f"| 差={diff:.2e} | n_seed={len(ref)}")

        plt.fill_between(fpr_grid, np.clip(mean_tpr - std_tpr, 0, 1),
                         np.clip(mean_tpr + std_tpr, 0, 1), color=color, alpha=0.15, lw=0)
        plt.plot(fpr_grid, mean_tpr, color=color, lw=lw,
                 label=f'{exp_name}  (AUC = {mean_auc:.3f} ± {std_auc:.3f}, n={len(seed_aucs)})')

    plt.plot([0, 1], [0, 1], 'k--', lw=lw, label='Random (AUC = 0.500)')
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=16)
    plt.ylabel('True Positive Rate (Sensitivity)', fontsize=16)
    title_mode = 'Mean ROC over seeds' if mode == 'mean_roc' else 'Pooled ensemble-probability ROC'
    plt.title(f'ROC Curves Comparison ({title_mode})', fontsize=16)
    plt.xticks(fontsize=13); plt.yticks(fontsize=13)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)

    from datetime import datetime
    now = datetime.now()
    timestamp = f"{now.strftime('%Y%m%d')}_{now.strftime('%H%M%S')}_{now.microsecond // 1000:03d}"
    filename = save_name or f"roc_curves_comparison_{mode}_{timestamp}.png"
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n📈 ROC曲线图已保存: {save_path}")


# ==================== 配对统计检验 ====================
def _wilcoxon(a, b, n):
    try:
        if n < 20:
            return stats.wilcoxon(a, b, mode='exact')
        return stats.wilcoxon(a, b, mode='approx')
    except TypeError:  # 旧版 scipy 无 mode 参数
        return stats.wilcoxon(a, b)


def _paired_test_block(summary_df, model_pairs, metric, results_records):
    for model_A, model_B in model_pairs:
        v_A = summary_df[summary_df['exp_name'] == model_A][metric].values
        v_B = summary_df[summary_df['exp_name'] == model_B][metric].values
        if len(v_A) == 0 or len(v_B) == 0:
            print(f"⚠️ 跳过 {model_A} vs {model_B}:至少一个模型无数据")
            continue
        min_len = min(len(v_A), len(v_B))
        if len(v_A) != len(v_B):
            print(f"⚠️ {model_A} (n={len(v_A)}) 与 {model_B} (n={len(v_B)}) 种子数不一致,截断为 {min_len} 个")
            v_A, v_B = v_A[:min_len], v_B[:min_len]

        v_A = np.array(v_A, dtype=float)
        v_B = np.array(v_B, dtype=float)
        keep = ~(np.isnan(v_A) | np.isnan(v_B))
        v_A, v_B = v_A[keep], v_B[keep]
        n = len(v_A)
        if n < 2:
            print(f"⚠️ 跳过 {model_A} vs {model_B}:有效种子数不足({n})")
            continue

        mean_A, std_A = np.mean(v_A), np.std(v_A, ddof=1)
        mean_B, std_B = np.mean(v_B), np.std(v_B, ddof=1)
        diff = v_A - v_B

        shapiro_p = stats.shapiro(diff)[1] if n >= 3 else 0.0
        alpha = 0.05
        if shapiro_p > alpha:
            test_name = "配对t检验"
            statistic, p_value = stats.ttest_rel(v_A, v_B)
        else:
            test_name = "Wilcoxon符号秩检验"
            statistic, p_value = _wilcoxon(v_A, v_B, n)

        conclusion = "显著差异" if p_value < alpha else "无显著差异"
        print("\n" + "=" * 60)
        print(f"配对比较[{metric}]: {model_A} vs {model_B}")
        print(f"种子数: {n}")
        print(f"{model_A} {metric}: {mean_A:.4f} ± {std_A:.4f}")
        print(f"{model_B} {metric}: {mean_B:.4f} ± {std_B:.4f}")
        print(f"平均差值 (A-B): {np.mean(diff):.4f}")
        print(f"检验方法: {test_name}, 统计量: {statistic:.4f}, p值: {p_value:.4f}")
        print(f"结论: {conclusion}")
        print("=" * 60)

        results_records.append({
            'Model_A': model_A, 'Model_B': model_B, 'Metric': metric, 'N_seeds': n,
            'A_mean': mean_A, 'A_std': std_A, 'B_mean': mean_B, 'B_std': std_B,
            'Mean_Diff': np.mean(diff), 'Shapiro_p': shapiro_p,
            'Test_method': test_name, 'Statistic': statistic, 'p_value': p_value,
            'Significant': "Yes" if p_value < alpha else "No"
        })


def pairwise_compare_and_save(summary_df, model_pairs, output_dir, metric_specs=PAIR_METRICS):
    for metric, res_filename in metric_specs:
        results_records = []
        _paired_test_block(summary_df, model_pairs, metric, results_records)
        if results_records:
            res_file = os.path.join(output_dir, res_filename)
            pd.DataFrame(results_records).to_csv(res_file, index=False, encoding='utf-8-sig')
            print(f"\n✅ 配对比较结果[{metric}]已保存: {res_file}")


# ==================== 种子分布小提琴图(问题3) ====================
def plot_seed_distribution(summary_df, agg_df, name='Accuracy', order=None):
    import seaborn as sns
    if order is None:
        candidates = ['Clinical5', 'Clinical51', 'Clinical55', 'Clinical56',
                      'Readfilms', 'Readfilms+5', 'Readfilms+51', 'Readfilms+55', 'Readfilms+56']
        present = set(summary_df['exp_name'].unique())
        order = [m for m in candidates if m in present] or sorted(present)

    fig, ax = plt.subplots(figsize=(14, 6.5))
    sns.violinplot(data=summary_df, x='exp_name', y=name, order=order,
                   inner='quartile', palette='pastel', ax=ax)

    for i, model in enumerate(order):
        sub = agg_df[agg_df['exp_name'] == model]
        if len(sub) == 0:
            continue
        mean_val = sub[name + '_mean'].values[0]
        median_val = sub[name + '_median'].values[0]
        ax.scatter(i, mean_val, marker='D', color='red', s=90, zorder=10, label='Mean' if i == 0 else "")
        ax.scatter(i, median_val, marker='o', color='darkgreen', s=90, zorder=10, label='Median' if i == 0 else "")

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=45, ha='right', fontsize=15)
    ax.tick_params(axis='y', labelsize=15)
    ax.set_xlabel('Model', fontsize=17)
    ax.set_ylabel(name, fontsize=17)
    ax.set_title(f'{name} distribution across seeds', fontsize=17)
    ax.legend(fontsize=14)
    fig.tight_layout()


def create_all_figures(agg_df, summary_df=None, output_dir=OUTPUT_DIR):
    """问题3:直接保存到 OUTPUT_DIR(变量,不是字符串),不再新建 plots 子目录。"""
    os.makedirs(output_dir, exist_ok=True)
    if summary_df is None:
        return
    for name in ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'AUC', 'F1', 'A', 'B', 'C', 'D']:
        if name not in summary_df.columns:
            continue
        plot_seed_distribution(summary_df, agg_df, name)
        out = os.path.join(output_dir, f'{name}_seed_distribution.png')
        plt.savefig(out, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"🖼️ 已保存: {out}")


# ==================== 主程序 ====================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. 收集所有 val_predictions.csv
    all_records = []
    for log_dir in LOG_DIRS:
        if not os.path.isdir(log_dir):
            print(f"⚠️ 目录不存在,跳过:{log_dir}")
            continue
        for dirpath, dirnames, filenames in os.walk(log_dir):
            if 'val_predictions.csv' in filenames:
                exp_name, seed, fold, valacc = parse_dirname(os.path.basename(dirpath))
                if exp_name is None:
                    print(f"⚠️ 无法解析目录名:{os.path.basename(dirpath)},跳过")
                    continue
                df = pd.read_csv(os.path.join(dirpath, 'val_predictions.csv'))
                if 'ID' not in df.columns:
                    df.rename(columns={'id': 'ID', 'true_label': 'True_Label',
                                       'predicted_label': 'Predicted_Label',
                                       'probability': 'Probability'}, inplace=True)
                for col in ['True_Label', 'Predicted_Label', 'Probability']:
                    if col in df.columns:
                        df[col] = clean_numeric_col(df[col])
                df['exp_name'] = exp_name
                df['seed'] = seed
                df['fold'] = fold
                all_records.append(df)
                print(f"✅ 已读取 {exp_name} | seed {seed} | fold {fold} | 样本数 {len(df)}")
    if not all_records:
        print("未找到任何 val_predictions.csv,请检查 LOG_DIRS 路径。")
        return

    # 2. 合并并标记亚组
    data_all = pd.concat(all_records, ignore_index=True)
    data_all['ID'] = data_all['ID'].astype(str)
    data_all['Subgroup'] = 'Other'
    data_all.loc[data_all['ID'].isin(GROUP_A), 'Subgroup'] = 'A (无史原发)'
    data_all.loc[data_all['ID'].isin(GROUP_B), 'Subgroup'] = 'B (有史原发)'
    data_all.loc[data_all['ID'].isin(GROUP_C), 'Subgroup'] = 'C (无史转移)'
    data_all.loc[data_all['ID'].isin(GROUP_D), 'Subgroup'] = 'D (有史转移)'

    # 3. 按模型+种子分组,生成宽表
    summary_list, detail_records = [], []
    for (exp_name, seed), grp_df in data_all.groupby(['exp_name', 'seed']):
        if grp_df['ID'].duplicated().any():
            dup_ids = grp_df[grp_df['ID'].duplicated()]['ID'].unique()
            print(f"⚠️ {exp_name} seed {seed} 中存在重复ID:{dup_ids},将保留首次出现")
            grp_df = grp_df.drop_duplicates(subset='ID', keep='first')

        overall = compute_metrics(grp_df, 'Overall')
        sub_a = compute_metrics(grp_df[grp_df['Subgroup'] == 'A (无史原发)'], 'A')
        sub_b = compute_metrics(grp_df[grp_df['Subgroup'] == 'B (有史原发)'], 'B')
        sub_c = compute_metrics(grp_df[grp_df['Subgroup'] == 'C (无史转移)'], 'C')
        sub_d = compute_metrics(grp_df[grp_df['Subgroup'] == 'D (有史转移)'], 'D')

        summary_list.append({
            'exp_name': exp_name, 'seed': seed,
            'AUC': overall['AUC'], 'Accuracy': overall['Accuracy'],
            'Sensitivity': overall['Sensitivity'], 'Specificity': overall['Specificity'],
            'Precision': overall['Precision'], 'F1': overall['F1'],
            'A': sub_a['Accuracy'], 'B': sub_b['Accuracy'],
            'C': sub_c['Accuracy'], 'D': sub_d['Accuracy'],
        })

        # ---- 问题1:默认不写任何 details_*.csv ----
        if SAVE_DETAILS:
            focus_df = grp_df[grp_df['Subgroup'].isin(['B (有史原发)', 'C (无史转移)'])]
            if len(focus_df) > 0:
                if DETAILS_MERGED:
                    detail_records.append(
                        focus_df[['ID', 'True_Label', 'Predicted_Label', 'Probability', 'Subgroup']]
                        .assign(exp_name=exp_name, seed=seed))
                else:
                    focus_df[['ID', 'True_Label', 'Predicted_Label', 'Probability', 'Subgroup']].to_csv(
                        os.path.join(OUTPUT_DIR, f'details_{exp_name}_seed{seed}.csv'),
                        index=False, encoding='utf-8-sig', quoting=csv.QUOTE_MINIMAL)

    # 4. 保存汇总宽表
    summary_df = pd.DataFrame(summary_list)
    cols = ['exp_name', 'seed', 'AUC', 'Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'F1', 'A', 'B', 'C', 'D']
    summary_df = summary_df[cols].sort_values(['exp_name', 'seed']).reset_index(drop=True)
    summary_file = os.path.join(OUTPUT_DIR, 'subgroup_summary_wide.csv')
    summary_df.to_csv(summary_file, index=False, encoding='utf-8-sig', quoting=csv.QUOTE_MINIMAL)

    if SAVE_DETAILS and DETAILS_MERGED and detail_records:
        merged_file = os.path.join(OUTPUT_DIR, 'details_B_C_all_models_seeds.csv')
        pd.concat(detail_records, ignore_index=True).to_csv(
            merged_file, index=False, encoding='utf-8-sig', quoting=csv.QUOTE_MINIMAL)
        print(f"📁 B/C 组明细(合并为1个文件)已保存:{merged_file}")

    # 5. 聚合摘要
    agg_df = aggregate_model_summary_enhanced(summary_df, OUTPUT_DIR)

    # 6. 种子分布图(与所有结果同目录)
    create_all_figures(agg_df, summary_df=summary_df, output_dir=OUTPUT_DIR)

    # 7. ROC 曲线(口径与汇总表一致)
    for grp in ROC_GROUPS:
        plot_roc_curves(data_all, OUTPUT_DIR, model_list=grp,
                        summary_df=summary_df, mode=ROC_MODE)

    # 8. 配对比较
    if MODEL_PAIRS:
        print("\n========== 开始配对比较 ==========")
        pairwise_compare_and_save(summary_df, MODEL_PAIRS, OUTPUT_DIR)
    else:
        print("\n未配置 MODEL_PAIRS,跳过配对比较。")

    # 9. 预览
    print("\n========== 宽表亚组汇总(前10行) ==========")
    print(summary_df.head(10).to_string(index=False))
    print("\n========== 模型聚合摘要(含95% CI) ==========")
    print(agg_df.to_string(index=False))
    print(f"\n全部结果已保存至: {OUTPUT_DIR}")
    print(" - subgroup_summary_wide.csv            :模型×种子的整体及四组指标")
    print(" - model_aggregated_summary_enhanced.csv:按模型的均值、标准差、95% CI")
    print(" - *_seed_distribution.png              :各指标种子分布小提琴图")
    print(" - roc_curves_comparison_*.png          :多模型 ROC 曲线对比图")
    if SAVE_DETAILS:
        print(" - details_*.csv                        :B组与C组逐样本预测明细")


#%%
if __name__ == '__main__':
    main()