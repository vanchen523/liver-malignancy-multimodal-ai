#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""提取门控融合模型中每个病人的门控值 g，按亚组画分布图。

对每个病人：取"该病人所在 outer-validation 折"的模型计算 g（OOF 风格，
该病人未参与该模型训练）；标准化参数直接用 checkpoint 里保存的 mu/sd。
跨 5 个训练种子取均值得到每个病人一个 g。亚组定义从 yazu4.py 的
GROUP_A..GROUP_D 解析（只取数据字面量，不 import 其绘图依赖）。

输出:
  results/gate_values_per_patient.csv   每病人逐种子 g + 均值 + 亚组
  ../figs/gate_values_by_subgroup.svg   亚组箱线图（另在主机渲染 PNG）
"""
import os, re, ast, sys
import numpy as np
import pandas as pd
import torch

# Workspace resolution: STUDY_WORKSPACE env var, else repository root
WS = os.environ.get('STUDY_WORKSPACE') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(WS)
sys.path.insert(0, WS)
PT = os.path.join(WS, 'preprocess_transfer')
CKPT = os.path.join(PT, 'results', 'gated_ckpt')
SEEDS = [22, 53, 84, 115, 146]
SCALE = 51
CSV_REL, N_FEAT = ('rerun/data/id_label_51_bin.csv', 51)


class GatedFusionHead(torch.nn.Module):
    """与 train_ctfusion.py 中定义一致（门控融合头）。"""

    def __init__(self, n_clin, n_ct, hid=64):
        super().__init__()
        self.clin = torch.nn.Sequential(torch.nn.Linear(n_clin, hid), torch.nn.ReLU(),
                                        torch.nn.Dropout(0.3))
        self.ct = torch.nn.Sequential(torch.nn.Linear(n_ct, hid), torch.nn.ReLU(),
                                      torch.nn.Dropout(0.3))
        self.gate = torch.nn.Sequential(torch.nn.Linear(2 * hid, hid), torch.nn.ReLU(),
                                        torch.nn.Linear(hid, 1), torch.nn.Sigmoid())
        self.cls = torch.nn.Sequential(torch.nn.Linear(2 * hid, 64), torch.nn.ReLU(),
                                       torch.nn.Dropout(0.4), torch.nn.Linear(64, 2))

    def gate_value(self, xc, xt):
        c = self.clin(xc)
        t = self.ct(xt)
        with torch.no_grad():
            return self.gate(torch.cat([c, t], 1)).squeeze(-1)


def load_data():
    df = pd.read_csv(os.path.join(WS, CSV_REL), encoding='gbk', header=0)
    ids, labels, feats = [], [], []
    for r in df.values:
        pid, lab = str(r[0]), int(float(r[1]))
        if lab not in (0, 1):
            continue
        ids.append(pid); labels.append(lab)
        feats.append([float(x) for x in r[2:2 + N_FEAT]])
    clin = np.array(feats, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)
    emb = np.load(os.path.join(PT, 'ct_features', 'ct_embeddings.npy'))
    cids = __import__('json').load(open(os.path.join(PT, 'ct_features', 'ids.json')))
    emb_map = {c: emb[i] for i, c in enumerate(cids)}
    keep = [i for i, pid in enumerate(ids) if pid in emb_map]
    ids = [ids[i] for i in keep]; labels = labels[keep]; clin = clin[keep]
    ct = np.array([emb_map[p] for p in ids], dtype=np.float32)
    print(f'[data] N={len(ids)} pos={int(labels.sum())}', flush=True)
    return ids, labels, clin, ct


def load_groups():
    src = open(os.path.join(WS, 'yazu4.py'), encoding='utf-8').read()
    groups = {}
    for g in ('A', 'B', 'C', 'D'):
        m = re.search(rf'GROUP_{g}\s*=\s*\[(.*?)\]', src, re.S)
        groups[g] = set(ast.literal_eval('[' + m.group(1) + ']'))
    return groups


def main():
    ids, labels, clin, ct = load_data()
    groups = load_groups()
    id2g = {}
    for g, s in groups.items():
        for pid in s:
            id2g[str(pid)] = g
    sub = [id2g.get(p, '?') for p in ids]
    print('[groups]', {g: sum(1 for s in sub if s == g) for g in 'ABCD'}, flush=True)

    nclin, nct = clin.shape[1], ct.shape[1]
    g_by_seed = {s: np.full(len(ids), np.nan) for s in SEEDS}
    for seed in SEEDS:
        d = os.path.join(CKPT, f'sc{SCALE}_s{seed}')
        if not os.path.isdir(d):
            print(f'[skip] 无 {d}', flush=True); continue
        for fi in range(5):
            ck = torch.load(os.path.join(d, f'fold{fi}.pt'), map_location='cpu',
                            weights_only=False)
            model = GatedFusionHead(nclin, nct)
            model.load_state_dict(ck['state']); model.eval()
            va = ck['va']
            def std(X, mu, sd):
                Z = (X - mu) / sd
                sd[sd < 1e-8] = 1.0
                return np.clip(Z, -5, 5).astype(np.float32)
            xc = torch.as_tensor(std(clin[va], ck['mu_c'].copy(), ck['sd_c'].copy()))
            xt = torch.as_tensor(std(ct[va], ck['mu_t'].copy(), ck['sd_t'].copy()))
            g = model.gate_value(xc, xt).numpy()
            g_by_seed[seed][va] = g
        print(f'[seed {seed}] done', flush=True)

    G = np.stack([g_by_seed[s] for s in SEEDS])          # (seeds, N)
    g_mean = np.nanmean(G, axis=0)
    df = pd.DataFrame({'id': ids, 'true_label': labels, 'subgroup': sub})
    for s in SEEDS:
        df[f'g_s{s}'] = G[SEEDS.index(s)]
    df['g_mean'] = g_mean
    out_csv = os.path.join(PT, 'results', 'gate_values_per_patient.csv')
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print('[save]', out_csv, flush=True)

    # ---- 汇总统计 ----
    print('\n==== gate value g summary (scale 51, mean over 5 seeds) ====')
    ok = ~np.isnan(g_mean)
    print(f'overall: mean={np.nanmean(g_mean):.3f} median={np.nanmedian(g_mean):.3f} '
          f'frac(g>0.5)={np.mean(g_mean[ok] > 0.5):.3f}')
    for g in 'ABCD':
        m = ok & np.array([s == g for s in sub])
        if m.sum():
            print(f'  group {g}: n={m.sum():3d} mean={g_mean[m].mean():.3f} '
                  f'median={np.median(g_mean[m]):.3f} frac(g>0.5)={np.mean(g_mean[m] > 0.5):.3f}')

    # ---- 箱线图 SVG ----
    def quart(v):
        v = np.sort(v)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        lo, hi = v[v >= q1 - 1.5 * (q3 - q1)].min(), v[v <= q3 + 1.5 * (q3 - q1)].max()
        out = [q1, med, q3, lo, hi, v[v < lo].tolist(), v[v > hi].tolist()]
        return out

    W, H = 900, 460
    y0, y1 = 90, 400                       # g=1 .. g=0
    def Y(v): return y1 - (y1 - y0) * v
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}">',
             '<rect width="%d" height="%d" fill="#FFFFFF"/>' % (W, H)]
    parts.append(f'<text x="{W/2}" y="36" font-family="Helvetica,Arial,sans-serif" '
                 f'font-size="17" font-weight="bold" text-anchor="middle" fill="#222">'
                 f'Per-patient gate value g by clinical subgroup</text>')
    parts.append(f'<text x="{W/2}" y="58" font-family="Helvetica,Arial,sans-serif" '
                 f'font-size="12" text-anchor="middle" fill="#777">'
                 f'Route 2 gated fusion · scale 51 · mean over 5 training seeds · OOF fold model</text>')
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<line x1="70" y1="{Y(t):.1f}" x2="{W-30}" y2="{Y(t):.1f}" '
                     f'stroke="#E3E3E8" stroke-width="1"/>')
        parts.append(f'<text x="58" y="{Y(t)+4:.1f}" font-family="Helvetica,Arial,sans-serif" '
                     f'font-size="11" text-anchor="end" fill="#666">{t:.2f}</text>')
    parts.append(f'<line x1="70" y1="{Y(0.5):.1f}" x2="{W-30}" y2="{Y(0.5):.1f}" '
                 f'stroke="#C0564C" stroke-width="1.2" stroke-dasharray="5,4"/>')
    parts.append(f'<text x="{W-34}" y="{Y(0.5)-6:.1f}" font-family="Helvetica,Arial,sans-serif" '
                 f'font-size="10.5" text-anchor="end" fill="#C0564C" font-style="italic">g = 0.5</text>')
    names = {'A': 'A (no-hx primary)', 'B': 'B (hx primary)', 'C': 'C (no-hx meta)',
             'D': 'D (hx meta)', '?': 'other'}
    rng = np.random.default_rng(0)
    for gi, g in enumerate('ABCD?'):
        m = ok & np.array([s == g for s in sub])
        if not m.sum():
            continue
        cx = 170 + gi * 180
        v = g_mean[m]
        q1, med, q3, lo, hi, ol, oh = quart(v)
        bw = 74
        parts.append(f'<rect x="{cx-bw/2}" y="{Y(q3):.1f}" width="{bw}" '
                     f'height="{max(Y(q1)-Y(q3),1):.1f}" fill="#ECE7F7" stroke="#7C6BB0" '
                     f'stroke-width="1.5" rx="3"/>')
        parts.append(f'<line x1="{cx}" y1="{Y(q3):.1f}" x2="{cx}" y2="{Y(hi):.1f}" '
                     f'stroke="#7C6BB0" stroke-width="1.3"/>')
        parts.append(f'<line x1="{cx}" y1="{Y(q1):.1f}" x2="{cx}" y2="{Y(lo):.1f}" '
                     f'stroke="#7C6BB0" stroke-width="1.3"/>')
        for yy in (Y(hi), Y(lo)):
            parts.append(f'<line x1="{cx-16}" y1="{yy:.1f}" x2="{cx+16}" y2="{yy:.1f}" '
                         f'stroke="#7C6BB0" stroke-width="1.3"/>')
        parts.append(f'<line x1="{cx-bw/2}" y1="{Y(med):.1f}" x2="{cx+bw/2}" y2="{Y(med):.1f}" '
                     f'stroke="#4E3B8E" stroke-width="2.4"/>')
        for val, o in zip(list(ol) + list(oh), rng.uniform(-14, 14, len(ol) + len(oh))):
            parts.append(f'<circle cx="{cx+o:.1f}" cy="{Y(val):.1f}" r="2.6" '
                         f'fill="#7C6BB0" opacity="0.55"/>')
        parts.append(f'<text x="{cx}" y="{H-42}" font-family="Helvetica,Arial,sans-serif" '
                     f'font-size="12.5" text-anchor="middle" fill="#222">{names[g]}</text>')
        parts.append(f'<text x="{cx}" y="{H-24}" font-family="Helvetica,Arial,sans-serif" '
                     f'font-size="11" text-anchor="middle" fill="#666">n={m.sum()} · '
                     f'mean={v.mean():.2f}</text>')
    parts.append('</svg>')
    out_svg = os.path.join(WS, 'figs', 'gate_values_by_subgroup.svg')
    open(out_svg, 'w', encoding='utf-8').write('\n'.join(parts))
    print('[save]', out_svg, flush=True)


if __name__ == '__main__':
    main()