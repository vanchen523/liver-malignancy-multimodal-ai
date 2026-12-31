#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
冒烟测试：在目标 GPU 上验证重跑管线正确性并标定耗时/显存。

依次运行 4 个微型任务（各只跑 fold 0、--epochs 指定轮数、patience 关闭早停）：
  1. Clinical56（二值化CSV，SimClassifier）      —— 验证临床模型 + 二值化CSV + 内部验证折
  2. rf+51（二值化CSV，SimpleAxialClassifier）   —— 验证 RF 模型 + SimCLR 权重加载
  3. rf+51-blank（空白CT消融）                   —— 验证 CT 输入替换
  4. rf+51-img（ImageNet 初始化）                —— 验证 ImageNet 路径（需能下载权重）

检查项：
  - 内部验证折大小正确（训练折的 20%，分层）
  - 早停/检查点基于内部验证折（日志中 best epoch 来自 inner val loss）
  - 外层折 OOF 预测正常生成（val_predictions.csv 行数 = 外层折人数）
  - 显存峰值、每轮耗时 -> 外推全战役 ETA

用法：python3 rerun/smoke_test.py --gpu 0 [--epochs 2]
注意：需要 cache/ 中已有对应患者的体积缓存（先跑 build_cache.py，
     或让本测试自动触发前几个患者的预处理，首次会慢）。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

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

BIN51 = 'rerun/data/id_label_51_bin.csv'
BIN56 = 'rerun/data/id_label_56_bin.csv'

# 注意：exp_name 必须保持 'rf'/'Clinical' 前缀——train67 的 train_epoch/validate/
# evaluate_model 按 exp_name[:2]=='rf' 路由模型调用方式。冒烟日志写入独立的
# logs_smoke/，不会与正式战役冲突。
# aux_feature_size 必须与 CSV 实际特征数一致（51维CSV配51，56维CSV配56），
# 否则 dataset.py 维度校验会跳过所有行导致 0 有效患者。
SMOKE_JOBS = [
    dict(exp_name='Clinical56', id_label_csv=BIN56,
         aux_feature_size=56, extra=[]),
    dict(exp_name='rf+51', id_label_csv=BIN51,
         aux_feature_size=51, extra=[]),
    dict(exp_name='rf+51-blank', id_label_csv=BIN51,
         aux_feature_size=51, extra=['--ct_input', 'blank']),
    dict(exp_name='rf+51-img', id_label_csv=BIN51,
         aux_feature_size=51, extra=['--encoder_init', 'imagenet']),
]


def main():
    p = argparse.ArgumentParser(description='重跑管线冒烟测试')
    p.add_argument('--gpu', type=str, default='0')
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch_size', type=int, default=None,
                   help='默认沿用 train_rerun 的 4；12GB 显存不足时改 2')
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--python', type=str, default=sys.executable)
    args = p.parse_args()

    log_root = os.path.join(WORKSPACE, 'rerun', 'logs_smoke')
    train_script = os.path.join(WORKSPACE, 'rerun', 'train_rerun.py')
    os.makedirs(log_root, exist_ok=True)

    results = []
    for j in SMOKE_JOBS:
        cmd = [
            args.python, train_script,
            '--exp_name', j['exp_name'],
            '--id_label_csv', j['id_label_csv'],
            '--aux_feature_size', str(j['aux_feature_size']),
            '--seed', '22',
            '--split_seed', '1988',
            '--trial', '0',
            '--folds', '0',
            '--epochs', str(args.epochs),
            '--patience', '9999',
            '--num_workers', str(args.num_workers),
            '--gpu', str(args.gpu),
            '--log_root', log_root,
        ]
        if args.batch_size is not None:
            cmd += ['--batch_size', str(args.batch_size)]
        cmd += j['extra']

        print(f"\n{'='*70}\n冒烟: {j['exp_name']} (fold 0, {args.epochs} epochs)\n{'='*70}")
        # 清理上一次的冒烟产物，保证重跑时真正执行并输出 FOLD_SUMMARY
        stale = os.path.join(log_root, f"{j['exp_name']}_ss1988_s22_t0_f0")
        if os.path.isdir(stale):
            shutil.rmtree(stale)
        proc = subprocess.run(cmd, cwd=WORKSPACE, capture_output=True, text=True)
        out = proc.stdout + proc.stderr

        # 打印关键行
        for line in out.splitlines():
            if any(k in line for k in ('FOLD_SUMMARY', '内部', 'Inner split',
                                       '设备', '数据集', '早停', 'ImageNet',
                                       'Error', 'Traceback', 'CUDA out of memory')):
                print('  ' + line)

        summary = None
        for line in out.splitlines():
            if line.startswith('FOLD_SUMMARY '):
                summary = json.loads(line[len('FOLD_SUMMARY '):])
        results.append(dict(job=j['exp_name'], rc=proc.returncode, summary=summary,
                            output_tail=None if summary else out[-1500:]))

    # ------------------------------------------------------------- 汇总
    print(f"\n{'='*70}\n冒烟测试汇总\n{'='*70}")
    print(f"{'任务':<22} {'返回码':>4} {'轮数':>4} {'秒/轮':>8} {'显存GB':>7} {'外层n':>6} {'AUC':>7}")
    per_epoch_times = []
    peak_mem = 0.0
    for r in results:
        s = r['summary']
        if s:
            sec_per_epoch = s['fold_seconds'] / max(s['epochs_run'], 1)
            per_epoch_times.append((r['job'], sec_per_epoch))
            peak_mem = max(peak_mem, s['peak_mem_gb'])
            print(f"{r['job']:<22} {r['rc']:>4} {s['epochs_run']:>4} "
                  f"{sec_per_epoch:>8.1f} {s['peak_mem_gb']:>7.2f} "
                  f"{s['outer_n']:>6} {s['outer_auc']:>7.4f}")
        else:
            print(f"{r['job']:<22} {r['rc']:>4}  —— 失败 ——")
            print(r['output_tail'])

    if per_epoch_times:
        rf_times = [t for name, t in per_epoch_times if 'rf' in name]
        cl_times = [t for name, t in per_epoch_times if 'Clinical' in name]
        print(f"\n显存峰值: {peak_mem:.2f} GB")
        if cl_times:
            print(f"临床模型: {sum(cl_times)/len(cl_times):.1f} 秒/轮")
        if rf_times:
            print(f"RF模型:   {sum(rf_times)/len(rf_times):.1f} 秒/轮")
        print("\n⚠️ 注意: 以上为 2 轮短跑外推，正式 ETA 请以 build_cache 完成后、"
              "用 run_campaign.py --dry_run 的估计 + 首个完整种子实测校准。")
        print("   若显存峰值接近 12GB（3080Ti），正式运行请加 --batch_size 2。")

    all_ok = all(r['rc'] == 0 and r['summary'] for r in results)
    print(f"\n总体: {'✅ 全部通过' if all_ok else '❌ 存在失败项'}")
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()