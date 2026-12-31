#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""堆叠(stacking)模型救 C/B——level-0(临床模型+CT-only模型 OOF 预测) → level-1 元分类器。
动机：C=无史转移(yuanfa=0 先验致临床误判原发)、B=有史原发(yuanfa=1 先验致临床误判转移)。
堆叠把 [P_clin, P_ct] 显式喂元分类器，让它学「临床与 CT 不一致时信 CT」：
  P_clin高+P_ct低 → 转移(C 救回)；P_clin低+P_ct高 → 原发(B 救回)。
P_clin=ctfusion_clinical{_sc scale}_s{seed}_oof.csv；P_ct=ctfusion_ct_s{seed}_oof.csv（CT 头与临床尺度无关）。
元特征：--meta pred=[P_clin,P_ct]（纯预测堆叠） | predfeat=[P_clin,P_ct,临床z]（加临床上下文）。
元分类器 SKF(1988) 5 折 + inner-split(0.2,3407) OOF、FocalLoss(γ2,逆频)、AdamW(5e-4,1e-2)、CosineWarmRestarts、逐折标准化 clip±5——同 ctfusion 协议。
用法：--scale 56 --seed S --gpu G --meta {pred,predfeat}"""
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
from train67 import FocalLoss  # noqa: E402

PT = os.path.join(WS, 'preprocess_transfer')
RES = os.path.join(PT, 'results')
SCALE_CONFIG = {
    50: ('rerun/data/id_label_50_bin.csv', 50),
    51: ('rerun/data/id_label_51_bin.csv', 51),
    55: ('id_label_55.csv', 55),
    56: ('rerun/data/id_label_56_bin.csv', 56),
}


def load_clinical_labels(scale):
    """返回 (ids, labels, clin)——限定到有 CT 的 229 队列，与 ctfusion load_data 同口径。"""
    csv_rel, n = SCALE_CONFIG[scale]
    df = pd.read_csv(os.path.join(WS, csv_rel), encoding='gbk', header=0)
    ids, labels, feats = [], [], []
    for r in df.values:
        pid = str(r[0]); lab = int(float(r[1]))
        if lab not in (0, 1):
            continue
        ids.append(pid); labels.append(lab)
        feats.append([float(x) for x in r[2:2 + n]])
    cids = json.load(open(os.path.join(PT, 'ct_features/ids.json')))
    emb_set = set(cids)
    keep = [i for i, p in enumerate(ids) if p in emb_set]
    ids = [ids[i] for i in keep]
    labels = np.array([labels[i] for i in keep], dtype=np.int64)
    clin = np.array([feats[i] for i in keep], dtype=np.float32)
    return ids, labels, clin


def read_oof_prob(path):
    df = pd.read_csv(path, encoding='utf-8-sig').drop_duplicates('id')
    df['id'] = df['id'].astype(str)
    return dict(zip(df['id'], df['probability'].astype(float)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scale', type=int, default=56, choices=[50, 51, 55, 56])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--gpu', default='1')
    ap.add_argument('--meta', default='pred', choices=['pred', 'predfeat'])
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--split', type=int, default=1988, help='折叠划分种子（SKF random_state）；默认 1988；20 划分重复 CV 用 1988,2001-2019')
    a = ap.parse_args()
    torch.cuda.set_device(int(a.gpu)); dev = torch.device('cuda')
    t0 = time.time()

    ids, labels, clin = load_clinical_labels(a.scale)
    clin_tag = '' if a.scale == 51 else f'_sc{a.scale}'
    sp = '' if a.split == 1988 else f'_sp{a.split}'
    clin_path = os.path.join(RES, f'ctfusion_clinical{clin_tag}_s{a.seed}{sp}_oof.csv')
    ct_path = os.path.join(RES, f'ctfusion_ct_s{a.seed}{sp}_oof.csv')
    if not os.path.exists(clin_path) or not os.path.exists(ct_path):
        print(f'[skip] 缺 level-0 OOF：{os.path.basename(clin_path)} 或 {os.path.basename(ct_path)}', flush=True); return
    pclin = read_oof_prob(clin_path); pct = read_oof_prob(ct_path)
    P_clin = np.array([pclin.get(p, np.nan) for p in ids], dtype=np.float64)
    P_ct = np.array([pct.get(p, np.nan) for p in ids], dtype=np.float64)
    if np.isnan(P_clin).any() or np.isnan(P_ct).any():
        print(f'[skip] 有 id 缺 level-0 预测（队列不对齐）', flush=True); return

    use_clin = (a.meta == 'predfeat')
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=a.split)
    folds = list(skf.split(np.zeros(len(labels)), labels))
    oof = np.full(len(labels), np.nan)
    for fi, (tr, va) in enumerate(folds):
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
        itr, iva = train_test_split(tr, test_size=0.2, stratify=labels[tr], random_state=3407)
        # 组装元特征
        cols = [P_clin, P_ct]
        if use_clin:
            mu = clin[itr].mean(0); sd = clin[itr].std(0); sd[sd < 1e-8] = 1.0
            cols.append(np.clip((clin - mu) / sd, -5, 5))
        X = np.concatenate([c[:, None] if c.ndim == 1 else c for c in cols], 1).astype(np.float64)
        mu2 = X[itr].mean(0); sd2 = X[itr].std(0); sd2[sd2 < 1e-8] = 1.0
        Xz = np.clip((X - mu2) / sd2, -5, 5)
        Xpt = torch.as_tensor(Xz, dtype=torch.float32); yt = torch.as_tensor(labels)
        n_feat = Xz.shape[1]
        model = torch.nn.Sequential(torch.nn.Linear(n_feat, 32), torch.nn.ReLU(),
                                    torch.nn.Dropout(0.3), torch.nn.Linear(32, 2)).to(dev)
        cnt = Counter(labels[itr].tolist()); ntr = len(itr)
        w = [ntr / cnt.get(c, 1) for c in range(2)]
        crit = FocalLoss(alpha=torch.tensor(w, dtype=torch.float32, device=dev), gamma=2.0)
        opt = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
        sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=2, eta_min=1e-6)
        tr_loader = DataLoader(Subset(TensorDataset(Xpt, yt), itr), batch_size=16, shuffle=True)
        iva_loader = DataLoader(Subset(TensorDataset(Xpt, yt), iva), batch_size=32)
        best_loss, best_state, pat = float('inf'), None, 0
        for ep in range(1, a.epochs + 1):
            model.train()
            for xb, yb in tr_loader:
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
            model.eval(); il = 0.0
            with torch.no_grad():
                for xb, yb in iva_loader:
                    xb, yb = xb.to(dev), yb.to(dev)
                    il += crit(model(xb), yb).item() * len(yb)
            il /= len(iva); sch.step()
            if il < best_loss - 1e-5:
                best_loss, best_state, pat = il, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
            else:
                pat += 1
                if pat >= a.patience:
                    break
        if best_state:
            model.load_state_dict(best_state)
        model.to(dev); model.eval()
        with torch.no_grad():
            oof[va] = torch.softmax(model(torch.as_tensor(Xz[va], dtype=torch.float32).to(dev)), 1)[:, 1].cpu().numpy()
        print(f'  [f{fi}] outer_auc={roc_auc_score(labels[va], oof[va]):.4f}', flush=True)

    auc = roc_auc_score(labels, oof)
    out = os.path.join(RES, f'ctstack_{a.meta}_sc{a.scale}_s{a.seed}{sp}_oof.csv')
    pd.DataFrame({'id': ids, 'true_label': labels, 'probability': oof}).to_csv(out, index=False, encoding='utf-8-sig')
    print(f'[merge] ctstack_{a.meta} sc{a.scale} s{a.seed} sp{a.split} OOF AUC={auc:.4f} ({time.time()-t0:.0f}s) -> {out}', flush=True)


if __name__ == '__main__':
    main()