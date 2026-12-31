#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gated 快捷方式电池（回应 R2-重6：历史因素单独改变输出的频率）
阶段1（主）推理时替换：用真实 yuanfa 训练的 gated 模型（存 ckpt），推理时把 yuanfa 列跨患者洗牌 →
      同一模型输出改变频率 flip_rate（rf 条件E 的正主复刻，扩到 gated + 5 种子 + 尺度 51/56）。
阶段2（机制）训练时替换：用「yuanfa 洗牌数据」重训 gated → 救回是否消失（救回是否经 yuanfa 中介）。
阶段3（sanity）训练时全特征行洗牌 → 应崩到近随机。
所有重跑先备份官方 OOF、跑完改名、再恢复官方文件（保护战役记录）。
输出：results/gated_shortcut_phase{1,2,3}.csv + 控制台汇总
"""
import sys, os, shutil, json
import numpy as np, pandas as pd
import torch
from sklearn.metrics import roc_auc_score

WS = os.environ.get('STUDY_WORKSPACE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PT = f'{WS}/preprocess_transfer'; RES = f'{PT}/results'
sys.path.insert(0, WS); sys.path.insert(0, PT)
import yazu4
import train_ctfusion as m

RS = 3407
SEEDS = [22, 53, 84, 115, 146]
SCALES = [51, 56]
YF_POS = {51: 0, 56: 5}          # clin 矩阵中 yuanfa 列位置（CSV 列2 / 列7 − 2）
SUBS = [('A', yazu4.GROUP_A), ('B', yazu4.GROUP_B), ('C', yazu4.GROUP_C), ('D', yazu4.GROUP_D)]
CKPT_ROOT = f'{RES}/gated_ckpt'
BK = f'{RES}/_backup_official'; os.makedirs(BK, exist_ok=True)


def official_path(scale, seed):
    tag = '' if scale == 51 else f'_sc{scale}'
    return f'{RES}/ctfusion_fusion_gated{tag}_s{seed}_oof.csv'


def protect_restore(scale, seed, mode):
    """mode: 'save' 备份官方OOF；'restore' 恢复"""
    op = official_path(scale, seed)
    bp = f'{BK}/gated{"" if scale==51 else "_sc56"}_s{seed}_oof.csv'
    if mode == 'save':
        if os.path.exists(op) and not os.path.exists(bp): shutil.copy(op, bp)
    else:
        if os.path.exists(bp): shutil.copy(bp, op)


def rename_out(scale, seed, new_name):
    tag = '' if scale == 51 else f'_sc56'
    old = f'{RES}/ctfusion_fusion_gated{tag}_s{seed}_oof.csv'
    new = f'{RES}/{new_name}{tag}_s{seed}_oof.csv'
    if os.path.exists(old): shutil.move(old, new)
    return new


def load_oof(path):
    df = pd.read_csv(path, encoding='utf-8-sig').drop_duplicates('id')
    df['id'] = df['id'].astype(str); df['pred'] = (df['probability'] >= 0.5).astype(int)
    return df


def met(df):
    y = df['true_label'].values; pr = df['pred'].values
    r = {'AUC': roc_auc_score(y, df['probability'].values), 'ACC': (y == pr).mean() * 100}
    for n, g in SUBS:
        msk = np.isin(df['id'].values, [str(x) for x in g]); r[n] = (y[msk] == pr[msk]).mean() * 100
    return r


# ---------- 阶段1：推理时替换 ----------
def phase1(gpu):
    print('=' * 100); print('阶段1（主）：推理时替换 yuanfa —— flip_rate / ΔAUC / 亚组ACC（同模型、5种子×2尺度）'); print('=' * 100)
    rows = []
    for scale in SCALES:
        ids, labels, clin, ct = m.load_data(scale)          # 229 队列、真实特征
        yf = clin[:, YF_POS[scale]].copy()
        rng = np.random.default_rng(RS); yf_sw = yf.copy(); rng.shuffle(yf_sw)
        clin_sw = clin.copy(); clin_sw[:, YF_POS[scale]] = yf_sw
        for seed in SEEDS:
            ck_dir = f'{CKPT_ROOT}/sc{scale}_s{seed}'
            if not os.path.exists(ck_dir):
                protect_restore(scale, seed, 'save')
                m.run_head('fusion_gated', seed, gpu, scale=scale, ct_input='real', split_seed=1988, ckpt_dir=ck_dir)
                rename_out(scale, seed, f'ctfusion_gatedckpt')
                protect_restore(scale, seed, 'restore')
            base = load_oof(f'{RES}/ctfusion_gatedckpt{"" if scale==51 else "_sc56"}_s{seed}_oof.csv')
            # 推理替换：逐折重建模型，真实 vs 洗牌 yuanfa 输入
            nclin = clin.shape[1]
            probs_sw = np.full(len(ids), np.nan)
            for fi in range(5):
                ck = torch.load(f'{ck_dir}/fold{fi}.pt', map_location='cpu', weights_only=False)  # 自产ckpt含numpy数组，需关weights_only
                model = m.GatedFusionHead(nclin, ct.shape[1]); model.load_state_dict(ck['state'])
                model.cuda().eval()
                def std(X, mu, sd): return np.clip((X - mu) / sd, -5, 5)
                mu_c, sd_c, mu_t, sd_t = ck['mu_c'], ck['sd_c'], ck['mu_t'], ck['sd_t']
                Xr = np.concatenate([std(clin, mu_c, sd_c), std(ct, mu_t, sd_t)], 1)
                Xs = np.concatenate([std(clin_sw, mu_c, sd_c), std(ct, mu_t, sd_t)], 1)
                with torch.no_grad():
                    pr_s = torch.softmax(model(torch.as_tensor(Xs[ck['va'], :nclin], dtype=torch.float32).cuda(),
                                               torch.as_tensor(Xs[ck['va'], nclin:], dtype=torch.float32).cuda()), 1)[:, 1].cpu().numpy()
                probs_sw[ck['va']] = pr_s
                del model; torch.cuda.empty_cache()
            sw = base.copy(); sw['probability'] = probs_sw; sw['pred'] = (probs_sw >= 0.5).astype(int)
            mb, ms = met(base), met(sw)
            flips = int((base['pred'].values != sw['pred'].values).sum())
            n = len(base)
            print(f'  sc{scale} s{seed}: flip={flips}/{n} ({flips/n*100:.1f}%)  AUC {mb["AUC"]:.4f}→{ms["AUC"]:.4f} (Δ{ms["AUC"]-mb["AUC"]:+.4f})  '
                  f'B {mb["B"]:.1f}→{ms["B"]:.1f}  C {mb["C"]:.1f}→{ms["C"]:.1f}')
            rows.append({'phase': '1_infer_swap', 'scale': scale, 'seed': seed, 'flip_n': flips, 'n': n,
                         'flip_rate': round(flips / n * 100, 2), 'auc_base': round(mb['AUC'], 4), 'auc_swap': round(ms['AUC'], 4),
                         'd_auc': round(ms['AUC'] - mb['AUC'], 4),
                         **{f'acc_{k}_base': round(mb[k], 1) for k in ['A', 'B', 'C', 'D']},
                         **{f'acc_{k}_swap': round(ms[k], 1) for k in ['A', 'B', 'C', 'D']}})
    pd.DataFrame(rows).to_csv(f'{RES}/gated_shortcut_phase1.csv', index=False, encoding='utf-8-sig')


# ---------- 阶段2/3：训练时替换 ----------
def phase23(gpu):
    print('\n' + '=' * 100); print('阶段2（机制）：yuanfa 洗牌重训 → 救回是否消失 ｜ 阶段3（sanity）：全特征洗牌 → 应崩'); print('=' * 100)
    orig = dict(m.SCALE_CONFIG)
    rows = []
    for cond, csvmap, prefix in [('2_yshuf_train', {51: 'rerun/data/id_label_51_yshuf.csv', 56: 'rerun/data/id_label_56_yshuf.csv'}, 'ctfusion_gshuf'),
                                  ('3_fshuf_train', {51: 'rerun/data/id_label_51_fshuf.csv', 56: 'rerun/data/id_label_56_fshuf.csv'}, 'ctfusion_gfshuf')]:
        for scale, csv_rel in csvmap.items():
            m.SCALE_CONFIG[scale] = (csv_rel, orig[scale][1])
            for seed in SEEDS:
                protect_restore(scale, seed, 'save')
                m.run_head('fusion_gated', seed, gpu, scale=scale, ct_input='real', split_seed=1988)
                new = rename_out(scale, seed, prefix)
                protect_restore(scale, seed, 'restore')
                df = load_oof(new); mm = met(df)
                print(f'  [{cond}] sc{scale} s{seed}: AUC={mm["AUC"]:.4f} B={mm["B"]:.1f} C={mm["C"]:.1f}')
                rows.append({'phase': cond, 'scale': scale, 'seed': seed, 'auc': round(mm['AUC'], 4),
                             'acc': round(mm['ACC'], 1), **{f'acc_{k}': round(mm[k], 1) for k in ['A', 'B', 'C', 'D']}})
    m.SCALE_CONFIG.clear(); m.SCALE_CONFIG.update(orig)
    pd.DataFrame(rows).to_csv(f'{RES}/gated_shortcut_phase23.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--gpu', default='1'); ap.add_argument('--phase', default='all')
    a = ap.parse_args()
    if a.phase in ('all', '1'): phase1(a.gpu)
    if a.phase in ('all', '23'): phase23(a.gpu)
    print('\n[shortcut battery DONE]')