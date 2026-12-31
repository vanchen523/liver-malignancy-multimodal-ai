#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
重跑战役运行器（组合2）：
  - 主重跑 main     ：13 个模型 × 10 个训练种子（固定划分 split_seed=1988）
                      含 4 个新消融变体（空白CT ×2、ImageNet初始化 ×2）
  - 重复CV repeatcv ：9 个原模型 × 20 个划分种子 × 1 个固定训练种子（2026）

用法（双卡各跑一个分片）：
  python3 rerun/run_campaign.py --campaign all --shard 0 --nshards 2 --gpu 0
  python3 rerun/run_campaign.py --campaign all --shard 1 --nshards 2 --gpu 1
预览任务计划与ETA：
  python3 rerun/run_campaign.py --campaign all --shard 0 --nshards 2 --gpu 0 --dry_run

断点续跑：已写完成标记（logs/.markers/*.done）的任务自动跳过。
"""
import argparse
import os
import subprocess
import sys
import time

# ---------------------------------------------------------------- 路径解析
def resolve_workspace():
    candidates = [
        os.environ.get('STUDY_WORKSPACE', ''),
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ]
    for c in candidates:
        if (os.path.isdir(os.path.join(c, 'rerun'))
                and os.path.isfile(os.path.join(c, 'train67.py'))):
            return c
    raise RuntimeError('workspace not found; set STUDY_WORKSPACE or run from the repository root')


WORKSPACE = resolve_workspace()

# ---------------------------------------------------------------- 实验定义
MAIN_SEEDS = [22, 53, 84, 115, 146, 177, 208, 239, 270, 301]  # legacy 种子序列前10个
REPEAT_SEED = 2026                                             # 重复CV固定训练种子
REPEAT_SPLIT_SEEDS = [1988] + list(range(2001, 2020))          # 20 个划分种子

BIN51 = 'rerun/data/id_label_51_bin.csv'
BIN56 = 'rerun/data/id_label_56_bin.csv'

MAIN_MODELS = [
    dict(exp_name='Clinical5',   id_label_csv='id_label_5.csv',   aux_feature_size=5),
    dict(exp_name='Clinical51',  id_label_csv=BIN51,              aux_feature_size=51),
    dict(exp_name='Clinical55',  id_label_csv='id_label_55.csv',  aux_feature_size=55),
    dict(exp_name='Clinical56',  id_label_csv=BIN56,              aux_feature_size=56),
    dict(exp_name='rf',          id_label_csv='id_label_rf.csv',  aux_feature_size=0),
    dict(exp_name='rf+5',        id_label_csv='id_label_5.csv',   aux_feature_size=5),
    dict(exp_name='rf+51',       id_label_csv=BIN51,              aux_feature_size=51),
    dict(exp_name='rf+55',       id_label_csv='id_label_55.csv',  aux_feature_size=55),
    dict(exp_name='rf+56',       id_label_csv=BIN56,              aux_feature_size=56),
    # ---- 新增消融变体（回应 R2-重5 / R1-6）----
    dict(exp_name='rf+51-blank', id_label_csv=BIN51,              aux_feature_size=51, ct_input='blank'),
    dict(exp_name='rf+56-blank', id_label_csv=BIN56,              aux_feature_size=56, ct_input='blank'),
    dict(exp_name='rf-img',      id_label_csv='id_label_rf.csv',  aux_feature_size=0,  encoder_init='imagenet'),
    dict(exp_name='rf+51-img',   id_label_csv=BIN51,              aux_feature_size=51, encoder_init='imagenet'),
]
REPEAT_MODELS = MAIN_MODELS[:9]  # 原 9 个模型参与重复CV

# 单种子(5折)估计耗时（GPU·小时，V100 历史日志实测；冒烟测试后可修正）
EST_CLINICAL = 0.317
EST_RF = 1.167


def build_jobs(campaign):
    jobs = []
    if campaign in ('main', 'all'):
        for m in MAIN_MODELS:
            for t, seed in enumerate(MAIN_SEEDS):
                jobs.append(dict(campaign='main', trial=t, seed=seed,
                                 split_seed=1988, **m))
    if campaign in ('repeatcv', 'all'):
        for m in REPEAT_MODELS:
            for t, ss in enumerate(REPEAT_SPLIT_SEEDS):
                jobs.append(dict(campaign='repeatcv', trial=t, seed=REPEAT_SEED,
                                 split_seed=ss, **m))
    return jobs


def job_cost(j):
    return EST_CLINICAL if not j['exp_name'].startswith('rf') else EST_RF


def balanced_shard(jobs, shard, nshards):
    """按耗时降序贪心均衡分配到各分片，返回本分片任务列表与各分片负载。"""
    order = sorted(range(len(jobs)), key=lambda i: -job_cost(jobs[i]))
    loads = [0.0] * nshards
    assign = [[] for _ in range(nshards)]
    for i in order:
        s = loads.index(min(loads))
        assign[s].append(jobs[i])
        loads[s] += job_cost(jobs[i])
    return assign[shard], loads


def filter_jobs(jobs, model_filter):
    """按模型族过滤任务：clinical=Clinical*（临床only），rf=rf*（影像/融合/消融）。"""
    if model_filter == 'clinical':
        return [j for j in jobs if j['exp_name'].startswith('Clinical')]
    if model_filter == 'rf':
        return [j for j in jobs if j['exp_name'].startswith('rf')]
    return jobs


def marker_path(j, log_root):
    return os.path.join(
        log_root, '.markers',
        f"{j['exp_name']}__ss{j['split_seed']}__s{j['seed']}__t{j['trial']}.done")


def main():
    p = argparse.ArgumentParser(description='重跑战役运行器')
    p.add_argument('--campaign', default='all', choices=['main', 'repeatcv', 'all'])
    p.add_argument('--model-filter', default='all',
                   choices=['all', 'clinical', 'rf'],
                   help='仅跑临床(Clinical*)或仅跑影像/融合(rf*)模型任务')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--nshards', type=int, default=1)
    p.add_argument('--gpu', type=str, default='0')
    p.add_argument('--log_root', type=str, default=None)
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--patience', type=int, default=None)
    p.add_argument('--batch_size', type=int, default=None)
    p.add_argument('--num_workers', type=int, default=None)
    p.add_argument('--python', type=str, default=sys.executable)
    args = p.parse_args()

    log_root = args.log_root or os.path.join(WORKSPACE, 'rerun', 'logs')
    jobs = filter_jobs(build_jobs(args.campaign), args.model_filter)
    shard_jobs, loads = balanced_shard(jobs, args.shard, args.nshards)
    todo = [j for j in shard_jobs if not os.path.exists(marker_path(j, log_root))]
    done = len(shard_jobs) - len(todo)

    eta_h = sum(job_cost(j) for j in todo)
    print(f"战役: {args.campaign} | 模型过滤: {args.model_filter} | "
          f"分片 {args.shard}/{args.nshards} | GPU {args.gpu}")
    print(f"总任务 {len(jobs)}，本分片 {len(shard_jobs)}（已完成 {done}，待跑 {len(todo)}）")
    print(f"各分片估计负载(GPU·h): {[round(x,1) for x in loads]}")
    print(f"本分片剩余 ETA: {eta_h:.1f} GPU·小时")

    if args.dry_run:
        print('\n--- 任务计划（本分片）---')
        for j in todo:
            print(f"  [{j['campaign']}] {j['exp_name']:<14} ss={j['split_seed']} "
                  f"seed={j['seed']} t={j['trial']} csv={os.path.basename(j['id_label_csv'])} "
                  f"ct={j.get('ct_input','real')} init={j.get('encoder_init','simclr')}")
        return

    os.makedirs(log_root, exist_ok=True)
    job_log_dir = os.path.join(log_root, 'job_logs')
    os.makedirs(job_log_dir, exist_ok=True)
    train_script = os.path.join(WORKSPACE, 'rerun', 'train_rerun.py')

    t_start = time.time()
    for k, j in enumerate(todo):
        cmd = [
            args.python, train_script,
            '--exp_name', j['exp_name'],
            '--id_label_csv', j['id_label_csv'],
            '--aux_feature_size', str(j['aux_feature_size']),
            '--seed', str(j['seed']),
            '--split_seed', str(j['split_seed']),
            '--trial', str(j['trial']),
            '--gpu', str(args.gpu),
            '--log_root', log_root,
        ]
        if j.get('ct_input'):
            cmd += ['--ct_input', j['ct_input']]
        if j.get('encoder_init'):
            cmd += ['--encoder_init', j['encoder_init']]
        for opt in ('epochs', 'patience', 'batch_size', 'num_workers'):
            v = getattr(args, opt)
            if v is not None:
                cmd += [f'--{opt}', str(v)]

        tag = f"{j['exp_name']}_ss{j['split_seed']}_s{j['seed']}_t{j['trial']}"
        log_file = os.path.join(job_log_dir, tag + '.log')
        print(f"\n[{k+1}/{len(todo)}] 启动 {tag} (GPU {args.gpu}) -> {log_file}")
        t0 = time.time()
        with open(log_file, 'w') as lf:
            rc = subprocess.call(cmd, cwd=WORKSPACE, stdout=lf, stderr=subprocess.STDOUT)
        elapsed = time.time() - t0
        remain = sum(job_cost(x) for x in todo[k+1:])
        print(f"    返回码={rc}, 耗时 {elapsed/60:.1f} 分钟, "
              f"剩余估计 {remain:.1f} GPU·小时")
        if rc != 0:
            print(f"    ⚠️ 任务失败，详见 {log_file}（继续后续任务）")

    print(f"\n分片 {args.shard} 全部结束，总墙钟时间 {(time.time()-t_start)/3600:.2f} 小时")


if __name__ == '__main__':
    main()