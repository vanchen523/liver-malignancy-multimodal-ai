#!/usr/bin/env python3
"""
生成二值化病史特征的 CSV（yuanfa → 0/1）。

背景：id_label_51.csv 与 id_label_56.csv 中的 yuanfa 列编码"肝外原发恶性肿瘤病史"
（0 = 无病史；非零 = 有病史，非零值为此前原发癌的部位/类型码）。
论文将其描述为二值基线特征 "history of extrahepatic primary malignancy"，
重跑时统一二值化（0/1），避免把部位码当作有序数意义的连续数值。

仅生成新文件，不修改工作区原有 CSV。
编码保持 GBK（与源文件一致，dataset.py 的多编码自动识别可读取）。
"""
import csv
import os

WORKSPACE = os.environ.get('STUDY_WORKSPACE', os.getcwd())
OUT_DIR = os.path.join(WORKSPACE, 'rerun', 'data')

# (源文件, 输出文件)：只有含 yuanfa 列的 CSV 需要二值化
TASKS = [
    ('id_label_51.csv', 'id_label_51_bin.csv'),
    ('id_label_56.csv', 'id_label_56_bin.csv'),
]


def binarize(src_name, dst_name):
    src = os.path.join(WORKSPACE, src_name)
    dst = os.path.join(OUT_DIR, dst_name)

    with open(src, encoding='gbk', newline='') as f:
        rows = list(csv.reader(f))

    header = rows[0]
    if 'yuanfa' not in header:
        raise ValueError(f"{src_name}: 未找到 yuanfa 列")
    yi = header.index('yuanfa')

    n_changed = 0
    n_nonzero = 0
    for r in rows[1:]:
        if not r or len(r) <= yi:
            continue
        val = r[yi].strip()
        try:
            v = float(val) if val else 0.0
        except ValueError:
            v = 0.0
        b = 1 if v != 0 else 0
        if b:
            n_nonzero += 1
        if r[yi] != str(b):
            n_changed += 1
        r[yi] = str(b)

    with open(dst, 'w', encoding='gbk', newline='') as f:
        csv.writer(f).writerows(rows)

    print(f"{src_name} -> {dst_name}: {len(rows)-1} 行, "
          f"yuanfa 非零(=有病史) {n_nonzero} 例, 值被改写 {n_changed} 处")
    return dst


if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    for src, dst in TASKS:
        binarize(src, dst)

    # 验证：二值化后 yuanfa≠0 的人数应与论文亚组 B(13)/D(60) 一致（232 行口径为 13/62）
    print('\n验证（232 行口径，应为 B=13, D=62；与 229 例队列的 13/60 对应，差 3 例为缺影像数据者）:')
    for dst in ['id_label_51_bin.csv', 'id_label_56_bin.csv']:
        with open(os.path.join(OUT_DIR, dst), encoding='gbk', newline='') as f:
            rows = list(csv.reader(f))
        header = rows[0]
        yi, li = header.index('yuanfa'), header.index('label')
        b = sum(1 for r in rows[1:] if r and r[yi] == '1' and r[li] == '1')
        d = sum(1 for r in rows[1:] if r and r[yi] == '1' and r[li] == '0')
        print(f"  {dst}: 原发+有病史(B)={b}, 转移+有病史(D)={d}")