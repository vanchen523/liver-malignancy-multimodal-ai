#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""20 划分 × 5 种子 全尺度网格补跑（审稿 R2-重3 双轴口径）。
网格：尺度 {5,50,51,55,56} × 头 {clinical, fusion_gated} × 20 划分 {1988,2001..2019} × 5 种子 {22,53,84,115,146}。
--ct_input real=真实CT(默认，跑 clinical+fusion_gated) / blank=CT置零空白对照(只跑 fusion_gated，输出 _ctblank 后缀)。
特性：跳过已存在 OOF（幂等/可续跑）；按 --shard 分片到双卡；每 run 后清显存；单 run 失败不中断。
用法（容器内，双卡各起一个进程）：
  python3 preprocess_transfer/run_scale_grid.py --gpu 0 --shard 0 --nshards 2
  python3 preprocess_transfer/run_scale_grid.py --gpu 1 --shard 1 --nshards 2 --ct_input blank
"""
import argparse, os, sys, time, gc, traceback
PT = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(PT)
sys.path.insert(0, WS)   # 兜底：train67 等在工作区根
sys.path.insert(0, PT)   # PT 在前：确保 import 到 preprocess_transfer/train_ctfusion.py（根目录有同名旧版会遮蔽）
from train_ctfusion import run_head

SCALES = [5, 50, 51, 55, 56]
HEADS = ['clinical', 'fusion_gated']
SPLITS = [1988] + list(range(2001, 2020))      # 20 划分（战役 REPEAT_SPLIT_SEEDS）
SEEDS = [22, 53, 84, 115, 146]                 # 5 种子（探究口径，与已有 split1988 数据对齐）


def out_path(kind, scale, seed, split, ct_input='real'):
    tag = '' if scale == 51 else f'_sc{scale}'
    if ct_input == 'blank':
        tag += '_ctblank'
    sp = '' if split == 1988 else f'_sp{split}'
    return os.path.join(PT, 'results', f'ctfusion_{kind}{tag}_s{seed}{sp}_oof.csv')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=2)
    ap.add_argument('--ct_input', default='real', choices=['real', 'blank'])
    a = ap.parse_args()
    # 空白对照只需 fusion_gated（clinical 无 CT 输入，置零无意义）
    heads = ['fusion_gated'] if a.ct_input == 'blank' else HEADS
    tasks = [(sc, hd, sp, sd) for sc in SCALES for hd in heads for sp in SPLITS for sd in SEEDS]
    mine = [t for i, t in enumerate(tasks) if i % a.nshards == a.shard]
    # t=(sc,hd,sp,sd) → out_path(kind=hd, scale=sc, seed=sd, split=sp, ct_input)
    todo = [t for t in mine if not os.path.exists(out_path(t[1], t[0], t[3], t[2], a.ct_input))]
    print(f'[grid] gpu={a.gpu} shard={a.shard}/{a.nshards} ct={a.ct_input} 网格总={len(tasks)} 本片={len(mine)} 待跑={len(todo)}', flush=True)
    t0 = time.time(); done = 0; fail = 0
    for i, (sc, hd, sp, sd) in enumerate(todo):
        try:
            auc = run_head(hd, sd, a.gpu, scale=sc, split_seed=sp, ct_input=a.ct_input)
            done += 1
            print(f'[grid {i+1}/{len(todo)}] sc{sc} {hd} s{sd} sp{sp} ct={a.ct_input} AUC={auc:.4f} 累计{time.time()-t0:.0f}s', flush=True)
        except Exception as e:
            fail += 1
            print(f'[grid FAIL] sc{sc} {hd} s{sd} sp{sp}: {e}', flush=True)
            traceback.print_exc()
        finally:
            gc.collect()
            try:
                import torch; torch.cuda.empty_cache()
            except Exception:
                pass
    print(f'[grid DONE] gpu={a.gpu} shard={a.shard} ct={a.ct_input} done={done} fail={fail} elapsed={time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()