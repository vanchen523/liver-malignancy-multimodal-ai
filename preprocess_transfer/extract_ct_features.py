#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CT 特征提取：冻结 SimCLR ResNet50 编码器，每患者取 K 张轴位切片平均池化 → 2048 维 CT embedding。
用于「CT 图像能否提升 B/C 亚组」的快速诊断探针（CT-only / 临床-only / 融合 头）。
缓存体积 cache/*.npy (512,128,128) [0,1]；输出 ct_embeddings.npy (N,2048) + ids.json。"""
import os, sys, glob, json
import numpy as np
import torch
import torch.nn as nn

WORKSPACE = os.environ.get('STUDY_WORKSPACE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(WORKSPACE)
sys.path.insert(0, WORKSPACE)
from simclr_model import SimCLRModel

K_SLICES = 64          # 每患者取多少张轴位切片
BATCH = 32
GPU = sys.argv[1] if len(sys.argv) > 1 else '1'   # PyTorch device: 0=3080Ti 1=V100 2=P40
OUT = os.path.join(WORKSPACE, 'preprocess_transfer', 'ct_features')
os.makedirs(OUT, exist_ok=True)

torch.cuda.set_device(int(GPU))
dev = torch.device('cuda')
print(f'[ctfeat] GPU={GPU} ({torch.cuda.get_device_name(dev)}) K={K_SLICES}', flush=True)

# ---- 加载冻结 SimCLR 编码器 ----
ckpt = torch.load(os.path.join(WORKSPACE, 'logs_simclr/simclr_pretrain_20260817_160701/best_model.pth'),
                  map_location='cpu')
sd = ckpt['model_state_dict']
enc_sd = {k.replace('encoder.', ''): v for k, v in sd.items() if k.startswith('encoder.')}
m = SimCLRModel(feature_dim=0, in_channels=1)
m.encoder.load_state_dict(enc_sd)
m.encoder.eval().to(dev)
for p in m.encoder.parameters():
    p.requires_grad = False
print(f'[ctfeat] 编码器加载完成（冻结）', flush=True)

# ---- 收集缓存体积 ----
cache_files = sorted(glob.glob(os.path.join(WORKSPACE, 'cache', '*.npy')))
ids = [os.path.splitext(os.path.basename(f))[0] for f in cache_files]
print(f'[ctfeat] 缓存体积 {len(cache_files)} 个', flush=True)

@torch.no_grad()
def real_slice_count(vol):
    """真实帧数：零填充追加在尾部（dataset.py L338-341），真实帧为开头连续非零块。"""
    nz = vol.max(axis=(1, 2)) > 0
    if nz.all():
        return len(nz)
    return int(np.argmax(~nz))


@torch.no_grad()
def embed_volume(vol):
    """vol: (512,128,128) numpy -> (2048,) 平均池化 embedding
    仅在真实存在的帧上等距采样 K_SLICES 帧（对齐论文 'valid axial CT slices'）。"""
    D = vol.shape[0]
    n_real = real_slice_count(vol)
    idx = np.linspace(0, n_real - 1, K_SLICES, dtype=int)
    slices = vol[idx]                                  # (K,128,128)
    x = torch.as_tensor(slices, dtype=torch.float32, device=dev)
    x = x.unsqueeze(1)                                # (K,1,128,128)
    outs = []
    for i in range(0, x.shape[0], BATCH):
        xb = x[i:i + BATCH]
        f = m.encoder(xb)                            # (b,2048,1,1)
        outs.append(f.flatten(1))                    # (b,2048)
    f = torch.cat(outs, 0)                           # (K,2048)
    return f.mean(0)                                 # (2048,)

embs, done_ids, n_reals = [], [], []
t0 = __import__('time').time()
for j, (pid, cf) in enumerate(zip(ids, cache_files)):
    try:
        vol = np.load(cf).astype(np.float32)
        e = embed_volume(vol)
        embs.append(e.cpu().numpy())
        done_ids.append(pid)
        n_reals.append(real_slice_count(vol))
    except Exception as ex:
        print(f'[ctfeat] 跳过 {pid}: {ex}', flush=True)
    if (j + 1) % 40 == 0:
        print(f'[ctfeat] {j+1}/{len(ids)}  ({__import__("time").time()-t0:.0f}s)', flush=True)

E = np.stack(embs, 0)                                # (N,2048)
np.save(os.path.join(OUT, 'ct_embeddings.npy'), E)
json.dump(done_ids, open(os.path.join(OUT, 'ids.json'), 'w'))
nr = np.array(n_reals)
print(f'[ctfeat] 真实帧数: min={nr.min()} med={int(np.median(nr))} max={nr.max()} '
      f'(全部 >= {K_SLICES}? {bool((nr >= K_SLICES).all())})', flush=True)
print(f'[ctfeat] 完成: embedding {E.shape}  range[{E.min():.2f},{E.max():.2f}]  总耗时 {__import__("time").time()-t0:.0f}s', flush=True)
print(f'[ctfeat] saved -> {OUT}/ct_embeddings.npy', flush=True)