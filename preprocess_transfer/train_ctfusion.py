#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CT 融合头训练器——探究「CT 图像能否提升 B/C 矛盾亚组」。
头：clinical（51 临床基线）/ ct（CT embedding 探针）/ fusion（临床+CT）。
协议同迁移：5 折 StratifiedKFold(1988)、inner-train/inner-val(0.2,3407)/outer-val、FocalLoss(γ2,逆频)、
AdamW(5e-4,1e-2)、CosineWarmRestarts(T0=10)、epochs100 patience15、逐折 StandardScaler（inner-train fit、clip±5）、fp32。
输入全部逐折标准化（临床 clip±5；CT z-score）。用法：--head {clinical,ct,fusion} --seed S --gpu G"""
import argparse, json, os, random, sys, time
from collections import Counter
import numpy as np
import pandas as pd
import torch, torch.optim as optim
from torch.utils.data import DataLoader, Subset, TensorDataset
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score

WS = os.environ.get('STUDY_WORKSPACE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(WS); sys.path.insert(0, WS)
from train67 import FocalLoss

PT = os.path.join(WS, 'preprocess_transfer')
SEEDS = [22, 53, 84, 115, 146]

# 临床尺度配置：scale -> (csv 相对路径, 特征数)。列0=id、列1=label、列[2:2+n]=特征（gbk）。
# 5=仅CT报告5特征(num/fenbu/huan/xue/linba,非传统临床) / 50=纯临床基线(无yuanfa) / 51=现ctfusion尺度(基线+yuanfa) / 55=55特征无yuanfa(raw) / 56=55+yuanfa(bin)
SCALE_CONFIG = {
    5: ('id_label_5.csv', 5),
    50: ('rerun/data/id_label_50_bin.csv', 50),
    51: ('rerun/data/id_label_51_bin.csv', 51),
    55: ('id_label_55.csv', 55),
    56: ('rerun/data/id_label_56_bin.csv', 56),
}


def load_data(scale=51):
    csv_rel, n_feat = SCALE_CONFIG[scale]
    ids, labels, feats = [], [], []
    df = pd.read_csv(os.path.join(WS, csv_rel), encoding='gbk', header=0)
    arr = df.values  # numpy
    for r in arr:
        pid = str(r[0]); lab = int(float(r[1]))
        if lab not in (0, 1): continue
        ids.append(pid); labels.append(lab)
        feats.append([float(x) for x in r[2:2 + n_feat]])
    clin = np.array(feats, dtype=np.float32)            # (N, n_feat)
    labels = np.array(labels, dtype=np.int64)
    # CT embedding 对齐 + **限定到有 CT 的 229 队列**（与迁移协议同 cohort）
    emb = np.load(os.path.join(PT, 'ct_features/ct_embeddings.npy'))   # (229,2048)
    cids = json.load(open(os.path.join(PT, 'ct_features/ids.json')))
    emb_map = {c: emb[i] for i, c in enumerate(cids)}
    keep = [i for i, pid in enumerate(ids) if pid in emb_map]
    ids = [ids[i] for i in keep]; labels = labels[keep]; clin = clin[keep]
    ct = np.array([emb_map[pid] for pid in ids], dtype=np.float32)
    print(f'[data] scale={scale}({n_feat}维) N={len(ids)}（限定有CT队列） clin={clin.shape} ct={ct.shape} pos={int(labels.sum())}', flush=True)
    return ids, labels, clin, ct

class Head(torch.nn.Module):
    def __init__(self, kind, n_clin, n_ct):
        super().__init__()
        self.kind = kind
        if kind == 'clinical':
            self.net = torch.nn.Sequential(torch.nn.Linear(n_clin, 128), torch.nn.ReLU(),
                                           torch.nn.Dropout(0.4), torch.nn.Linear(128, 2))
        elif kind == 'ct':
            self.net = torch.nn.Sequential(torch.nn.Linear(n_ct, 128), torch.nn.ReLU(),
                                           torch.nn.Dropout(0.4), torch.nn.Linear(128, 2))
        else:  # fusion / fusion_pca（拼接后单干路）
            self.net = torch.nn.Sequential(torch.nn.Linear(n_clin + n_ct, 128), torch.nn.ReLU(),
                                           torch.nn.Dropout(0.4), torch.nn.Linear(128, 2))
    def forward(self, x):
        return self.net(x)

class BranchHead(torch.nn.Module):
    """分支融合：临床干路 + CT 干路各自投影 → 拼接 → 分类。保临床主导、CT 注入 B/C 信号。"""
    def __init__(self, n_clin, n_ct, hid=64):
        super().__init__()
        self.clin = torch.nn.Sequential(torch.nn.Linear(n_clin, hid), torch.nn.ReLU(), torch.nn.Dropout(0.3))
        self.ct = torch.nn.Sequential(torch.nn.Linear(n_ct, hid), torch.nn.ReLU(), torch.nn.Dropout(0.3))
        self.fuse = torch.nn.Sequential(torch.nn.Linear(2 * hid, hid), torch.nn.ReLU(),
                                        torch.nn.Dropout(0.4), torch.nn.Linear(hid, 2))
    def forward(self, xc, xt):
        return self.fuse(torch.cat([self.clin(xc), self.ct(xt)], 1))

class GatedFusionHead(torch.nn.Module):
    """门控融合（新建）：临床干路恒在（保 yuanfa 先验/护 D），CT 干路经逐样本门控 g∈(0,1) 注入（救 B/C）。
    g=sigmoid(gate([c,t]))；分类用 [c, g·t]——一致例(A/D) g→0 少注入 CT、矛盾例(B/C) g→1 多注入 CT。"""
    def __init__(self, n_clin, n_ct, hid=64):
        super().__init__()
        self.clin = torch.nn.Sequential(torch.nn.Linear(n_clin, hid), torch.nn.ReLU(), torch.nn.Dropout(0.3))
        self.ct = torch.nn.Sequential(torch.nn.Linear(n_ct, hid), torch.nn.ReLU(), torch.nn.Dropout(0.3))
        self.gate = torch.nn.Sequential(torch.nn.Linear(2 * hid, hid), torch.nn.ReLU(),
                                        torch.nn.Linear(hid, 1), torch.nn.Sigmoid())
        self.cls = torch.nn.Sequential(torch.nn.Linear(2 * hid, 64), torch.nn.ReLU(),
                                       torch.nn.Dropout(0.4), torch.nn.Linear(64, 2))
    def forward(self, xc, xt):
        c = self.clin(xc); t = self.ct(xt)
        g = self.gate(torch.cat([c, t], 1))          # [B,1] 逐样本 CT 信任权重
        return self.cls(torch.cat([c, g * t], 1))    # 临床干路 + 门控 CT

def run_head(kind, seed, gpu, scale=51, epochs=100, patience=15, ct_pca_dim=32, ct_input='real', split_seed=1988, ckpt_dir=None):
    torch.cuda.set_device(int(gpu)); dev = torch.device('cuda')
    ids, labels, clin, ct = load_data(scale)
    two_input = kind in ('fusion_branch', 'fusion_gated')
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=split_seed)
    folds = list(skf.split(np.zeros(len(labels)), labels))
    oof = np.full(len(labels), np.nan)
    for fi, (tr, va) in enumerate(folds):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        itr, iva = train_test_split(tr, test_size=0.2, stratify=labels[tr], random_state=3407)
        # 逐折标准化（inner-train fit）
        def std_fit(X, tr_idx, clip=None):
            mu = X[tr_idx].mean(0); sd = X[tr_idx].std(0); sd[sd < 1e-8] = 1.0
            Z = (X - mu) / sd
            if clip: Z = np.clip(Z, -clip, clip)
            return Z
        clin_z = std_fit(clin, itr, clip=5.0)
        ct_z = std_fit(ct, itr, clip=5.0)
        if ct_input == 'blank': ct_z = np.zeros_like(ct_z)   # 空白CT对照：CT内容置零（架构/容量不变、无信息）
        # fusion_pca：逐折 PCA 降维 CT（inner-train fit，无泄漏）
        if kind == 'fusion_pca':
            from sklearn.decomposition import PCA
            n_comp = min(ct_pca_dim, len(itr), ct_z.shape[1])
            ct_use = PCA(n_components=n_comp, random_state=0).fit(ct_z[itr]).transform(ct_z)
        else:
            ct_use = ct_z
        if kind == 'clinical': X = clin_z
        elif kind == 'ct': X = ct_z
        else: X = np.concatenate([clin_z, ct_use], 1)
        Xpt = torch.as_tensor(X, dtype=torch.float32); yt = torch.as_tensor(labels)
        nclin = clin.shape[1]
        # class weights + FocalLoss
        cnt = Counter(labels[itr].tolist()); ntr = len(itr)
        w = [ntr / cnt.get(c, 1) for c in range(2)]
        crit = FocalLoss(alpha=torch.tensor(w, dtype=torch.float32, device=dev), gamma=2.0)
        if kind == 'fusion_gated': model = GatedFusionHead(nclin, ct_use.shape[1]).to(dev)
        elif two_input: model = BranchHead(nclin, ct_use.shape[1]).to(dev)
        else: model = Head(kind, nclin, ct_use.shape[1]).to(dev)
        opt = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
        sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=2, eta_min=1e-6)
        tr_loader = DataLoader(Subset(TensorDataset(Xpt, yt), itr), batch_size=16, shuffle=True)
        iva_loader = DataLoader(Subset(TensorDataset(Xpt, yt), iva), batch_size=32)
        if two_input:
            def fwd(m, xb): return m(xb[:, :nclin], xb[:, nclin:])
        else:
            def fwd(m, xb): return m(xb)
        best_loss, best_ep, best_state, pat = float('inf'), -1, None, 0
        for ep in range(1, epochs + 1):
            model.train(); tl = 0.0
            for xb, yb in tr_loader:
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad(); loss = crit(fwd(model, xb), yb); (loss).backward(); opt.step()
                tl += loss.item() * len(yb)
            model.eval(); il = 0.0
            with torch.no_grad():
                for xb, yb in iva_loader:
                    xb, yb = xb.to(dev), yb.to(dev)
                    il += crit(fwd(model, xb), yb).item() * len(yb)
            il /= len(iva); sch.step()
            if il < best_loss - 1e-5: best_loss, best_ep, best_state, pat = il, ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
            else:
                pat += 1
                if pat >= patience: break
        if best_state: model.load_state_dict(best_state)
        # 可选：保存逐折检查点 + 标准化参数 + 折索引（快捷方式推理时替换输入用；默认关闭、不影响既有行为）
        if ckpt_dir and best_state:
            os.makedirs(ckpt_dir, exist_ok=True)
            mu_c = clin[itr].mean(0); sd_c = clin[itr].std(0); sd_c[sd_c < 1e-8] = 1.0
            mu_t = ct[itr].mean(0); sd_t = ct[itr].std(0); sd_t[sd_t < 1e-8] = 1.0
            torch.save({'state': best_state, 'fold': fi, 'split_seed': split_seed, 'seed': seed,
                        'scale': scale, 'kind': kind, 'itr': itr, 'va': va,
                        'mu_c': mu_c, 'sd_c': sd_c, 'mu_t': mu_t, 'sd_t': sd_t},
                       os.path.join(ckpt_dir, f'fold{fi}.pt'))
        model.to(dev); model.eval()
        with torch.no_grad():
            probs = torch.softmax(fwd(model, torch.as_tensor(X[va], dtype=torch.float32).to(dev)), 1)[:, 1].cpu().numpy()
        oof[va] = probs
        print(f'  [f{fi}] best_ep={best_ep} outer_auc={roc_auc_score(labels[va], oof[va]):.4f}', flush=True)
    auc = roc_auc_score(labels, oof)
    tag = '' if scale == 51 else f'_sc{scale}'
    if ct_input == 'blank': tag += '_ctblank'
    sp = '' if split_seed == 1988 else f'_sp{split_seed}'
    out = os.path.join(PT, 'results', f'ctfusion_{kind}{tag}_s{seed}{sp}_oof.csv')
    pd.DataFrame({'id': ids, 'true_label': labels, 'probability': oof}).to_csv(out, index=False, encoding='utf-8-sig')
    print(f'[merge] ctfusion_{kind}{tag} seed={seed} sp={split_seed} OOF AUC={auc:.4f} -> {out}', flush=True)
    return auc

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--head', required=True,
                    choices=['clinical', 'ct', 'fusion', 'fusion_pca', 'fusion_branch', 'fusion_gated'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--gpu', default='1')
    ap.add_argument('--scale', type=int, default=51, choices=[5, 50, 51, 55, 56])
    ap.add_argument('--ct_pca_dim', type=int, default=32)
    ap.add_argument('--ct_input', default='real', choices=['real', 'blank'],
                    help='blank=CT embedding 置零（空白内容对照：检验救 B/C 是 CT 内容还是架构/容量）')
    ap.add_argument('--split', type=int, default=1988,
                    help='折叠划分种子（SKF random_state）；默认 1988=战役主划分；20 划分重复 CV 用 1988,2001-2019')
    ap.add_argument('--ckpt_dir', default=None,
                    help='可选：保存逐折检查点+标准化参数（快捷方式推理测试用）；默认不保存')
    a = ap.parse_args()
    t0 = time.time()
    auc = run_head(a.head, a.seed, a.gpu, scale=a.scale, ct_pca_dim=a.ct_pca_dim, ct_input=a.ct_input, split_seed=a.split, ckpt_dir=a.ckpt_dir)
    print(f'[done] {a.head} sc{a.scale} s{a.seed} sp{a.split} ct={a.ct_input} AUC={auc:.4f} ({time.time()-t0:.0f}s)', flush=True)