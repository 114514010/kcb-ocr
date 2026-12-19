#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KCB-OCR 分类权重评估（eval_cls.py）

tune_thresh.py 是给旧 GAP 头（Dense cls_fc / cls_logits）写的，
cls_auto.py 产物是同构头（Conv2D(C,1) → 沿高平均 → 沿时间最大），
两者的权重文件名对不上，所以单独写这一个：结构、holdout 切分、判据
全部按 cls_auto.py 原样复刻，只做评估、不训练。

用法
  python3 eval_cls.py --ckpt cls_auto/best.weights.h5
  python3 eval_cls.py --ckpt cls_auto/bb_ep3.weights.h5 --top 10
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_def import build_all, mem_mb  # noqa: E402,F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join(HERE, "s2", "data_12k.npz"))
    ap.add_argument("--charset", default=os.path.join(HERE, "charset.txt"))
    ap.add_argument("--ckpt", default=os.path.join(HERE, "cls_auto", "best.weights.h5"))
    ap.add_argument("--holdout", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--top", type=int, default=8, help="打印多少个最差样本")
    args = ap.parse_args()

    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    L = tf.keras.layers

    lines = [l.rstrip("\n") for l in open(args.charset, encoding="utf-8")]
    C = len(lines)

    d = np.load(args.npz, allow_pickle=True)
    X = d["x"]
    texts = [str(t) for t in d["texts"]]
    N = X.shape[0]

    ch2i = {c: i for i, c in enumerate(lines)}
    YM = np.zeros((N, C - 1), np.float32)
    for i, t in enumerate(texts):
        for ch in set(t):
            j = ch2i.get(ch)
            if ch.isspace() or j is None or j == 0:
                continue
            YM[i, j - 1] = 1.0

    ho = min(args.holdout, N // 10)
    ho_idx = np.arange(N - ho, N)
    Xh = (X[ho_idx].astype(np.float32) / 255.0)[..., None]
    gth = YM[ho_idx] > 0.5
    n_gt = int(gth.sum())
    emp = gth.sum(axis=1) == 0

    _, m_bb, _ = build_all(C)
    inp, bb = m_bb.input, m_bb.output
    y = L.Conv2D(C, 1, padding="same", name="auto_logits_2d")(bb)
    y = L.Lambda(lambda t: tf.reduce_mean(t, axis=1), name="auto_pool_h")(y)
    y = L.Lambda(lambda t: tf.reduce_max(t[:, :, 1:], axis=1), name="auto_pool_t")(y)
    m = tf.keras.Model(inp, y, name="kcb_auto_cls")

    print("[model] 同构头 参数量 {:,}（主干 {:,}）".format(
        m.count_params(), m_bb.count_params()), flush=True)
    if not os.path.exists(args.ckpt):
        print("[abort] 找不到权重 %s" % args.ckpt, flush=True)
        sys.exit(2)
    m_bb.load_weights(args.ckpt)
    print("[load] %s  %.1f MB" % (args.ckpt, os.path.getsize(args.ckpt) / 1e6), flush=True)

    lg = np.concatenate([m(Xh[i:i + args.batch], training=False).numpy()
                         for i in range(0, ho, args.batch)], axis=0)

    TAU = np.arange(-8.0, 8.001, 0.25)
    rows = []
    for tau in TAU:
        pr = lg > tau
        tp = int((pr & gth).sum())
        npr = int(pr.sum())
        prec = tp / npr if npr else 0.0
        rec = tp / n_gt if n_gt else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        exact = int((pr == gth).all(axis=1).sum())
        rows.append((f1, tau, prec, rec, npr, exact))

    rows.sort(key=lambda r: -r[0])
    print("\n=== holdout %d 条（空课 %d，真值正位 %d）===" % (ho, int(emp.sum()), n_gt), flush=True)
    print("  τ       F1      P       R     点亮   字集合全对", flush=True)
    for f1, tau, prec, rec, npr, exact in rows[:6]:
        print(" %+5.2f  %.3f  %.3f  %.3f  %5d   %d/%d" % (tau, f1, prec, rec, npr, exact, ho),
              flush=True)

    f1, tau, prec, rec, npr, exact = rows[0]
    print("\n[判读] 最佳 τ=%+.2f  F1 %.3f  P %.3f  R %.3f  点亮 %d/真值 %d  字集合全对 %d/%d (%.1f%%)"
          % (tau, f1, prec, rec, npr, n_gt, exact, ho, 100.0 * exact / ho), flush=True)

    pr = lg > tau
    diffs = []
    for i in range(ho):
        fp = int((pr[i] & ~gth[i]).sum())
        fn = int((~pr[i] & gth[i]).sum())
        if fp or fn:
            diffs.append((fp + fn, i, fp, fn))
    diffs.sort(reverse=True)
    k = min(args.top, len(diffs))
    print("\n=== 错例 %d/%d 条，最差 %d 条 ===" % (len(diffs), ho, k), flush=True)
    for _, i, fp, fn in diffs[:k]:
        gt = [lines[j + 1] for j in np.where(gth[i])[0]]
        pd = [lines[j + 1] for j in np.where(pr[i])[0]]
        print(" #%d fp=%d fn=%d\n   真值: %s\n   点亮: %s" % (i, fp, fn, "".join(gt), "".join(pd)),
              flush=True)


if __name__ == "__main__":
    main()
