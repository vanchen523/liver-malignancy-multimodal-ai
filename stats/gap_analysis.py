#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""缺口补做 · 后处理分析包（全部从既有 OOF 概率计算，无 GPU）
P0-a  20×5 救回/内容Δ 的患者层面 bootstrap CI + 与划分级胜场的口径对齐
P0-b  主线模型（gated/predfeat）校准：Brier/ECE/斜率
P1-d  决策曲线分析 DCA（净获益）
P1-e  交互检验：yuanfa尺度×CT内容 → B/C（双重差 DoD + 患者bootstrap CI）
P1-f  多重比较 FDR（BH）：主家族 8 检验 + 扩展家族
P1-g  B 组功效/MDE：n=13 能检出多大效应、确认观察效应需多少 n
输出：stats/gap_analysis/G0*.csv(+png)
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

WS = os.environ.get('STUDY_WORKSPACE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, WS); sys.path.insert(0, f'{WS}/preprocess_transfer')
import yazu4
RES = f'{WS}/preprocess_transfer/results'
OUT = f'{WS}/stats/gap_analysis'; os.makedirs(OUT, exist_ok=True)
SUBS = [('A', yazu4.GROUP_A), ('B', yazu4.GROUP_B), ('C', yazu4.GROUP_C), ('D', yazu4.GROUP_D)]
SPLITS = [1988] + list(range(2001, 2020)); SEEDS = [22, 53, 84, 115, 146]
SCALES = [5, 50, 51, 55, 56]
B_BOOT = 2000
rng = np.random.default_rng(2026)


def load(path):
    if not os.path.exists(path): return None
    df = pd.read_csv(path, encoding='utf-8-sig').drop_duplicates('id')
    df['id'] = df['id'].astype(str)
    return df


def tag(scale): return '' if scale == 51 else f'_sc{scale}'
def sps(split): return '' if split == 1988 else f'_sp{split}'
def cf(scale, head, split, seed, blank=False):
    suf = '_ctblank' if blank else ''
    return f'{RES}/ctfusion_{head}{tag(scale)}{suf}_s{seed}{sps(split)}_oof.csv'


# ============ 数据加载：每尺度 3 配置 × 100 run 的患者层面正确率矩阵 ============
def patient_correct_matrix(scale):
    """返回 (ids, labels, cor[3,229], probs{kind:array229})
    cor[k] = 该配置下每患者跨 100 run（20划分×5种子）的平均正确率(0-1)；probs = 平均概率。
    ⚠️ 修复：旧版 dict 逐 run 覆盖 → 实际只取最后一个 run；现改为累加列表再平均。"""
    acc = {0: {}, 1: {}, 2: {}}
    prob = {0: {}, 1: {}, 2: {}}
    lab_map = {}
    for kind, (head, blank) in enumerate([('clinical', False), ('fusion_gated', False), ('fusion_gated', True)]):
        for split, seed in [(s, d) for s in SPLITS for d in SEEDS]:
            df = load(cf(scale, head, split, seed, blank))
            if df is None: continue
            y = df['true_label'].values; pr = (df['probability'].values >= 0.5).astype(int); pv = df['probability'].values
            for i, pid in enumerate(df['id'].values):
                acc[kind].setdefault(pid, []).append(int(pr[i] == y[i]))   # ⚠️修复2：累加「正确性」(pred==label)，旧版误累加预测值 → label=0 的 C/D 组符号翻转
                prob[kind].setdefault(pid, []).append(float(pv[i]))
                lab_map[pid] = int(y[i])
    ids = sorted(acc[0])
    labels = np.array([lab_map[p] for p in ids])
    cor = np.stack([np.array([np.mean(acc[k][p]) for p in ids]) for k in (0, 1, 2)])
    probs = {k: np.array([np.mean(prob[k][p]) for p in ids]) for k in (0, 1, 2)}
    return ids, labels, cor, probs


def main():
    print('=' * 100); print('P0-a 患者层面 bootstrap CI（20×5 campaign）'); print('=' * 100)
    G01, G04, G05_rows, D_content = [], [], [], {}
    data = {}
    for scale in SCALES:
        ids, labels, cor, probs = patient_correct_matrix(scale)
        data[scale] = (ids, labels, cor, probs)
        n = len(ids); masks = {nm: np.isin(ids, [str(x) for x in g]) for nm, g in SUBS}
        B = rng.integers(0, n, size=(B_BOOT, n))
        for dname, di in [('救回Δ(真实−临床)', 1), ('内容Δ(真实−空白)', 2)]:
            pass
        deltas = {'救回Δ': cor[1] - cor[0], '内容Δ': cor[1] - cor[2]}   # ⚠️修复3：内容Δ=真实−空白（旧版误用 空白−临床=架构Δ）
        for dname, D in deltas.items():
            line = f'  尺度{scale} {dname}: '
            for nm, msk in masks.items():
                gi = np.where(msk)[0]
                Dg = D[gi]
                Bg = rng.integers(0, len(gi), size=(B_BOOT, len(gi)))
                bs = Dg[Bg].mean(1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                p_up = (bs <= 0).sum() + 1; p_lo = (bs >= 0).sum() + 1
                p2 = min(1.0, 2 * min(p_up, p_lo) / (B_BOOT + 1))
                G01.append({'scale': scale, 'delta': dname, 'subgroup': nm, 'n_pat': int(msk.sum()),
                            'mean': round(float(Dg.mean()), 4), 'ci_lo': round(float(lo), 4), 'ci_hi': round(float(hi), 4),
                            'p_boot2': round(float(p2), 4)})
                line += f'{nm} {Dg.mean()*100:+.1f}pp[{lo*100:+.1f},{hi*100:+.1f}] '
            print(line)
        # 存患者层面内容Δ（交互检验用）
        D_content[scale] = deltas['内容Δ']
        # P1-e 用：内容Δ 按亚组
        for nm, msk in masks.items():
            G05_rows.append({'scale': scale, 'subgroup': nm})
    pd.DataFrame(G01).to_csv(f'{OUT}/G01_患者层面CI_20x5.csv', index=False, encoding='utf-8-sig')

    # 口径对齐表：患者CI（G01）× run级/划分级胜场（T02）——胜场=方向一致性、CI=显著性
    print('\n  口径对齐（患者CI vs run级/划分级胜场）:')
    t02 = pd.read_csv(f'{WS}/stats/tables/T02_三方分解_20x5.csv')
    align = []
    for scale in [51, 56]:
        for dname, tname in [('救回Δ', '救回Δ(真实−临床)'), ('内容Δ', '内容Δ(真实−空白)')]:
            for nm in ['B', 'C']:
                row = [r for r in G01 if r['scale'] == scale and r['delta'] == dname and r['subgroup'] == nm][0]
                t = t02[(t02['scale'] == scale) & (t02['delta'] == tname) & (t02['metric'] == nm)]
                align.append({'scale': scale, 'delta': dname, 'subgroup': nm,
                              'patient_mean_pp': round(row['mean'] * 100, 1),
                              'patient_ci_pp': f"[{row['ci_lo']*100:+.1f},{row['ci_hi']*100:+.1f}]",
                              'patient_p': row['p_boot2'],
                              'run_level_mean_pp': round(float(t['mean'].iloc[0]), 1) if len(t) else None,
                              'win_run': f"{int(t['win_run'].iloc[0])}/{int(t['n_run'].iloc[0])}" if len(t) else None,
                              'win_split': f"{int(t['win_split'].iloc[0])}/{int(t['n_split'].iloc[0])}" if len(t) else None})
    pd.DataFrame(align).to_csv(f'{OUT}/G01b_口径对齐_51_56.csv', index=False, encoding='utf-8-sig')
    for a in align:
        print(f"    sc{a['scale']} {a['delta']} {a['subgroup']}: 患者 {a['patient_mean_pp']:+.1f}pp{a['patient_ci_pp']} p={a['patient_p']} | run级 {a['run_level_mean_pp']:+.1f}pp 胜场{a['win_run']} 划分{a['win_split']}")

    print('\n' + '=' * 100); print('P1-e 交互检验：内容Δ 的 yuanfa尺度×亚组 双重差（DoD = 含yuanfa尺度均值 − 无yuanfa尺度均值）'); print('=' * 100)
    for nm in ['B', 'C']:
        msk_map = {s: np.isin(data[s][0], [str(x) for x in dict(SUBS)[nm]]) for s in SCALES}
        Dm = {s: data[s][2][1] - data[s][2][2] for s in SCALES}   # ⚠️修复3b：内容Δ(真实−空白) per patient
        n = len(data[51][0])
        dod_bs = []
        idxB = {s: np.where(msk_map[s])[0] for s in SCALES}
        for b in range(B_BOOT):
            vals = {}
            for s in SCALES:
                gi = idxB[s]
                bg = rng.integers(0, len(gi), len(gi))
                vals[s] = Dm[s][gi[bg]].mean()
            dod = np.nanmean([vals[51], vals[56]]) - np.nanmean([vals[50], vals[55]])
            dod_bs.append(dod)
        dod_bs = np.array(dod_bs) * 100
        lo, hi = np.percentile(dod_bs, [2.5, 97.5])
        obs = (np.mean([Dm[51][idxB[51]].mean(), Dm[56][idxB[56]].mean()]) -
               np.mean([Dm[50][idxB[50]].mean(), Dm[55][idxB[55]].mean()])) * 100
        p2 = min(1.0, 2 * min((dod_bs <= 0).sum(), (dod_bs >= 0).sum()) / (B_BOOT + 1))
        print(f'  {nm}组 DoD = {obs:+.1f}pp  95%CI[{lo:+.1f},{hi:+.1f}]  p={p2:.3f}  → ' + ('显著（救回确属 yuanfa 尺度特异）' if lo > 0 or hi < 0 else 'CI 含 0（方向一致但患者层面不显著）'))
        G04_rows = {'subgroup': nm, 'DoD_pp': round(obs, 1), 'ci_lo': round(lo, 1), 'ci_hi': round(hi, 1), 'p_boot2': round(p2, 4)}
        pd.DataFrame([G04_rows]).to_csv(f'{OUT}/G04_交互检验_DoD.csv', mode='a' if nm == 'C' else 'w',
                                         header=not (nm == 'C'), index=False, encoding='utf-8-sig')

    print('\n' + '=' * 100); print('P0-b 主线模型校准（split1988×5种子，与战役校准同口径）'); print('=' * 100)
    CAL = [('clinical51', lambda s: cf(51, 'clinical', 1988, s)),
           ('gated51', lambda s: cf(51, 'fusion_gated', 1988, s)),
           ('gated51_blank', lambda s: cf(51, 'fusion_gated', 1988, s, True)),
           ('clinical56', lambda s: cf(56, 'clinical', 1988, s)),
           ('gated56', lambda s: cf(56, 'fusion_gated', 1988, s)),
           ('gated56_blank', lambda s: cf(56, 'fusion_gated', 1988, s, True)),
           ('stack_pred56', lambda s: f'{RES}/ctstack_pred_sc56_s{s}_oof.csv'),
           ('stack_predfeat56', lambda s: f'{RES}/ctstack_predfeat_sc56_s{s}_oof.csv')]
    cal_rows = []
    for name, fn in CAL:
        br, ec, sl = [], [], []
        for s in SEEDS:
            df = load(fn(s))
            if df is None: continue
            y = df['true_label'].values.astype(float); p = np.clip(df['probability'].values, 1e-6, 1 - 1e-6)
            br.append(np.mean((p - y) ** 2))
            bins = np.linspace(0, 1, 11); e = 0.0
            for i in range(10):
                msk = (p >= bins[i]) & (p < bins[i + 1] if i < 9 else p <= bins[i + 1])
                if msk.sum() > 0: e += msk.sum() / len(p) * abs(y[msk].mean() - p[msk].mean())
            ec.append(e)
            import statsmodels.api as sm
            lg = sm.add_constant(np.log(p / (1 - p)))
            fit = sm.GLM(y, lg, family=sm.families.Binomial()).fit()
            sl.append(fit.params[1])
        cal_rows.append({'model': name, 'n_runs': len(br), 'Brier': round(np.mean(br), 4), 'Brier_sd': round(np.std(br), 4),
                         'ECE': round(np.mean(ec), 4), 'ECE_sd': round(np.std(ec), 4),
                         'cal_slope': round(np.mean(sl), 3), 'slope_sd': round(np.std(sl), 3)})
        print(f"  {name:<18} Brier={np.mean(br):.4f}  ECE={np.mean(ec):.4f}  斜率={np.mean(sl):.3f}±{np.std(sl):.3f}")
    pd.DataFrame(cal_rows).to_csv(f'{OUT}/G02_主线模型校准.csv', index=False, encoding='utf-8-sig')

    print('\n' + '=' * 100); print('P1-d 决策曲线分析 DCA（患者层面平均概率，阈值 0.02–0.98）'); print('=' * 100)
    ts = np.arange(0.02, 0.99, 0.02)
    dca = {t: [] for t in ts}
    labels51 = data[51][1]
    prev = labels51.mean()
    dca_rows = []
    for name, fn in CAL:
        P = {}
        for s in SEEDS:
            df = load(fn(s))
            if df is None: continue
            for pid, pr in zip(df['id'].values, df['probability'].values): P[pid] = P.get(pid, 0) + pr
        nruns = sum(1 for s in SEEDS if load(fn(s)) is not None)
        p = np.array([P.get(pid, 0) / nruns for pid in data[51][0]])
        nb_treatall = prev - (1 - prev) * ts / (1 - ts)
        line = f'  {name:<18}'
        for i, t in enumerate(ts):
            pos = p >= t
            tp = (pos & (labels51 == 1)).sum(); fp = (pos & (labels51 == 0)).sum()
            nb = (tp - fp * t / (1 - t)) / len(p)
            dca_rows.append({'model': name, 'threshold': round(t, 2), 'net_benefit': round(nb, 4)})
            if abs(t - 0.30) < 1e-9 or abs(t - 0.50) < 1e-9: line += f' NB@{t:.2f}={nb:+.3f}'
        print(line + f'   （treat-all@0.50={nb_treatall[24]:+.3f}）')
    pd.DataFrame(dca_rows).to_csv(f'{OUT}/G03_DCA.csv', index=False, encoding='utf-8-sig')
    plt.figure(figsize=(8, 5))
    for name, _ in CAL:
        sub = pd.DataFrame(dca_rows); sub = sub[sub['model'] == name]
        plt.plot(sub['threshold'], sub['net_benefit'], label=name)
    plt.plot(ts, prev - (1 - prev) * ts / (1 - ts), 'k--', label='Treat-All')
    plt.axhline(0, color='gray', lw=0.8); plt.xlabel('Threshold probability'); plt.ylabel('Net benefit')
    plt.title('Decision Curve Analysis (split1988 x 5 seeds, patient-averaged)'); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(f'{OUT}/G03_DCA.png', dpi=150); plt.close()
    print('  图: G03_DCA.png')

    print('\n' + '=' * 100); print('P1-f FDR（BH）：主家族=51/56 B/C × 救回/内容（8检验，患者bootstrap p）'); print('=' * 100)
    fam = [r for r in G01 if r['scale'] in (51, 56) and r['subgroup'] in ('B', 'C')]
    pv = [r['p_boot2'] for r in fam]
    rej, q, _, _ = multipletests(pv, alpha=0.05, method='fdr_bh')
    for r, qq, rj in zip(fam, q, rej):
        print(f"  sc{r['scale']} {r['delta']} {r['subgroup']}: mean={r['mean']*100:+.1f}pp p={r['p_boot2']:.3f} q_BH={qq:.3f} {'*' if rj else ''}")
        G05_rows_f = {'scale': r['scale'], 'delta': r['delta'], 'subgroup': r['subgroup'],
                      'mean_pp': round(r['mean'] * 100, 1), 'p_raw': r['p_boot2'], 'q_BH': round(float(qq), 4), 'sig_0.05': bool(rj)}
        pd.DataFrame([G05_rows_f]).to_csv(f'{OUT}/G05_FDR.csv', mode='a' if r is not fam[0] else 'w',
                                           header=r is fam[0], index=False, encoding='utf-8-sig')

    print('\n' + '=' * 100); print('P1-g B组功效/MDE（配对设计，n=13，精确McNemar模拟）'); print('=' * 100)
    ids, labels, cor, _ = data[56]
    mB = np.isin(ids, [str(x) for x in yazu4.GROUP_B])
    cor_real_B, cor_clin_B = cor[1][mB], cor[0][mB]      # 100-run 平均正确率
    # 多数票口径的不一致对
    maj_real = (cor_real_B >= 0.5).astype(int); maj_clin = (cor_clin_B >= 0.5).astype(int)
    b01 = int(((maj_real == 1) & (maj_clin == 0)).sum()); b10 = int(((maj_real == 0) & (maj_clin == 1)).sum())
    nB = int(mB.sum())
    from scipy.stats import binomtest
    disc = b01 + b10
    p_mc = binomtest(min(b01, b10), disc, 0.5).pvalue if disc > 0 else 1.0
    print(f'  观察（sc56 多数票，n={nB}）: real独对={b01} clin独对={b10} 不一致对={disc} 精确McNemar p={p_mc:.3f}')
    obs_net = (b01 - b10) / nB
    # 功效模拟：给定每患者不一致率与净效应的比例，模拟精确McNemar
    def power(net_pat, n_pat, Bsim=4000, seed=7):
        r = np.random.default_rng(seed)
        q01 = 0.5 * (disc / nB + net_pat); q10 = 0.5 * (disc / nB - net_pat)   # 保持总不一致率
        q01 = min(max(q01, 0), 1); q10 = min(max(q10, 0), 1)
        hits = 0
        for _ in range(Bsim):
            x01 = r.binomial(n_pat, q01); x10 = r.binomial(n_pat, q10)
            d2 = x01 + x10
            if d2 == 0: continue
            pv = binomtest(min(x01, x10), d2, 0.5).pvalue
            hits += pv < 0.05
        return hits / Bsim
    pow_rows = []
    print('  n=13 的功效曲线（真实净效应 = k/13 名患者）:')
    for k in range(0, 9):
        pw = power(k / nB, nB)
        pow_rows.append({'n': nB, 'true_net_patients': k, 'true_net_pp': round(k / nB * 100, 1), 'power_80': round(pw, 3)})
        print(f'    净效应 {k}/13 ({k/nB*100:+.1f}pp): power={pw:.2f}')
    # 确认观察效应所需 n（80% power）
    n_need = None
    for n_try in range(nB, 400, 5):
        if power(obs_net, n_try) >= 0.8: n_need = n_try; break
    print(f'  观察净效应 {obs_net*100:+.1f}pp：n=13 功效不足；达 80% 功效需 n≈{n_need if n_need else ">400"}（B组）')
    pow_rows.append({'n': 'needed_for_80pct', 'true_net_patients': round(obs_net * 100, 1), 'true_net_pp': 'pp', 'power_80': n_need})
    pd.DataFrame(pow_rows).to_csv(f'{OUT}/G06_B组功效MDE.csv', index=False, encoding='utf-8-sig')

    print('\nDONE → stats/gap_analysis/')


if __name__ == '__main__':
    main()