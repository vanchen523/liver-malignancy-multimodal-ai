#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一次性构建 CT 体积缓存（仅需 CPU，无需 GPU）：
  DICOM -> 重采样(体素 2.0×0.8×0.8) -> HU 截断[-150,1000]归一化到[0,1]
        -> 固定 512 帧（截断/零填充） -> 128×128 -> cache/{patient_id}.npy

与 legacy 管线完全一致（复用 dataset.py 的 CT3DDataset，参数同 train67.py 默认值），
因此重建的缓存与原始实验所用体积逐体素相同（管线确定性）。

规模：229 例 × ~33.5MB ≈ 7.7GB；预计 1–4 小时（取决于磁盘/CPU）。
幂等：已存在且非空的缓存文件自动跳过，可中断续跑。

用法：python3 rerun/build_cache.py
"""
import os
import sys
import time

import numpy as np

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
if WORKSPACE not in sys.path:
    sys.path.insert(0, WORKSPACE)

from dataset import CT3DDataset  # noqa: E402


def main():
    data_root = os.path.join(os.path.dirname(WORKSPACE), 'ct_data', 'new_dataset')
    cache_dir = os.path.join(WORKSPACE, 'cache')
    os.makedirs(cache_dir, exist_ok=True)

    print(f"data_root: {data_root}")
    print(f"cache_dir: {cache_dir}")

    # 用最轻量的 id_label_rf.csv（aux=0）触发扫描与缓存；体积缓存与 CSV 无关
    dataset = CT3DDataset(
        root_dir=data_root,
        id_label_csv=os.path.join(WORKSPACE, 'id_label_rf.csv'),
        max_slices=512,
        cache_dir=cache_dir,
        aux_feature_size=0,
    )
    n = len(dataset)
    print(f"有效患者: {n} 例")

    skipped, built, failed = 0, 0, []
    t0 = time.time()
    for i in range(n):
        pid = dataset.patient_data[i]['id']
        cache_file = dataset.patient_data[i]['cache_file']
        if cache_file and os.path.exists(cache_file) and os.path.getsize(cache_file) > 0:
            skipped += 1
            continue
        try:
            vol = dataset.get_volume(i)
            if vol.shape != (512, 128, 128):
                failed.append((pid, f'shape={vol.shape}'))
            else:
                built += 1
        except Exception as e:  # noqa: BLE001
            failed.append((pid, str(e)))
        done = skipped + built + len(failed)
        if done % 10 == 0:
            rate = done / max(time.time() - t0, 1e-6)
            print(f"  进度 {done}/{n}（跳过{skipped} 新建{built} 失败{len(failed)}）"
                  f" {rate:.2f} 例/秒")

    # 终检：全零缓存（预处理失败的占位符）告警
    zero_cache = []
    for i in range(n):
        pid = dataset.patient_data[i]['id']
        cf = dataset.patient_data[i]['cache_file']
        if cf and os.path.exists(cf):
            try:
                v = np.load(cf, mmap_mode='r')
                if float(v.max()) == 0.0:
                    zero_cache.append(pid)
            except Exception:  # noqa: BLE001
                zero_cache.append(pid + '(unreadable)')

    print(f"\n完成: 跳过 {skipped}, 新建 {built}, 异常 {len(failed)}, "
          f"总耗时 {(time.time()-t0)/60:.1f} 分钟")
    if failed:
        print("异常患者:")
        for pid, msg in failed:
            print(f"  {pid}: {msg}")
    if zero_cache:
        print(f"⚠️ 全零缓存（疑似预处理失败，训练时会以零体积占位）: {len(zero_cache)} 例")
        for pid in zero_cache:
            print(f"  {pid}")
        print("建议核对这些患者的 DICOM 数据后再启动重跑。")


if __name__ == '__main__':
    main()