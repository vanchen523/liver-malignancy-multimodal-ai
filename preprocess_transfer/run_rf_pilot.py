#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""rf 试点 runner：尺度 {51,56} × {CT真实, blank空白} × 5 划分 {1988,2001-2004} × 种子 {22}。
调用 train_rf_ct.py（已修复 blank：CTInputWrapper 置零体积）。跳过已存在 OOF；双卡分片。
用法（容器内双卡各起一个）：
  python3 preprocess_transfer/run_rf_pilot.py --gpu 0 --shard 0 --nshards 2
  python3 preprocess_transfer/run_rf_pilot.py --gpu 1 --shard 1 --nshards 2
"""
import argparse, os, subprocess, sys, time
PT = os.path.dirname(os.path.abspath(__file__)); WS = os.path.dirname(PT)
LOG = os.path.join(PT, 'logs')
SCALES = {51: ('rerun/data/id_label_51_bin.csv', 51, 'rf+51'),
          56: ('rerun/data/id_label_56_bin.csv', 56, 'rf+56')}
SPLITS = [1988, 2001, 2002, 2003, 2004]   # 试点 5 划分
SEEDS = [22]


def out_path(scale, ct_input, split, seed):
    csv, aux, name = SCALES[scale]
    tag = 'CT' if ct_input == 'real' else 'blank'
    return os.path.join(LOG, f'{name}-{tag}_scaled_ss{split}_s{seed}_oof.csv')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', default='0'); ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=2)
    a = ap.parse_args()
    tasks = [(sc, ci, sp, sd) for sc in [51, 56] for ci in ['real', 'blank'] for sp in SPLITS for sd in SEEDS]
    mine = [t for i, t in enumerate(tasks) if i % a.nshards == a.shard]
    todo = [t for t in mine if not os.path.exists(out_path(*t))]
    print(f'[rfpilot] gpu={a.gpu} shard={a.shard}/{a.nshards} 总={len(tasks)} 本片={len(mine)} 待跑={len(todo)}', flush=True)
    t0 = time.time()
    for i, (sc, ci, sp, sd) in enumerate(todo):
        csv, aux, name = SCALES[sc]
        tag = 'CT' if ci == 'real' else 'blank'
        exp = f'{name}-{tag}'
        runlog = os.path.join(LOG, f'rfpilot_{exp}_ss{sp}_s{sd}.log')
        cmd = ['python3', os.path.join(PT, 'train_rf_ct.py'), '--exp_name', exp, '--scale', 'scaled',
               '--seed', str(sd), '--gpu', a.gpu, '--ct_input', ci, '--split_seed', str(sp),
               '--id_label_csv', csv, '--aux_feature_size', str(aux)]
        print(f'[rfpilot {i+1}/{len(todo)}] {exp} ss{sp} s{sd} 启动 ({time.time()-t0:.0f}s)', flush=True)
        with open(runlog, 'w') as fh:
            rc = subprocess.run(cmd, cwd=WS, stdout=fh, stderr=subprocess.STDOUT).returncode
        ok = os.path.exists(out_path(sc, ci, sp, sd))
        auc = ''
        if ok:
            for ln in open(runlog, encoding='utf-8', errors='ignore'):
                if 'MERGED OOF AUC=' in ln:
                    auc = ln.split('MERGED OOF AUC=')[1].split(' ')[0]
        print(f'[rfpilot {i+1}/{len(todo)}] {exp} ss{sp} s{sd} rc={rc} oof={ok} AUC={auc} ({time.time()-t0:.0f}s)', flush=True)
    print(f'[rfpilot DONE] gpu={a.gpu} shard={a.shard} elapsed={time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()