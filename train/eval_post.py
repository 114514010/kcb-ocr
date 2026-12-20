#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真实 35 格上的四组对照：原图 / 只裁首尾非汉字 / 只擦表格线 / 擦线+裁标点。

结论（已实测）：裁标点 +1 格；形态学擦线 −4 格（中文字横画 40px，与表格线不可分）。

用法: python3 eval_post.py <权重.h5> [real35目录]
"""
import sys, os
import numpy as np
from PIL import Image
import tensorflow as tf
from model_def import build_all

W = sys.argv[1]
root = sys.argv[2] if len(sys.argv) > 2 else "real35"
chars = [l.rstrip("\n") for l in open("charset.txt", encoding="utf-8") if l.strip()]
C = len(chars)
m, _, _ = build_all(C, blank_bias=-6.0)
m.load_weights(W)
lg = m.get_layer("logits_2d").output
if len(lg.shape) == 4:
    lg = tf.keras.layers.Lambda(lambda t: tf.reduce_mean(t, axis=1))(lg)
ext = tf.keras.Model(m.input, lg)


def box(mask, kh, kw):
    a = mask.astype(np.int32)
    c = a.cumsum(0).cumsum(1)
    c = np.pad(c, ((1, 0), (1, 0)))
    H, Wd = a.shape
    s = c[kh:, kw:] - c[:-kh, kw:] - c[kh:, :-kw] + c[:-kh, :-kw]
    out = np.zeros((H, Wd), np.int32)
    out[:s.shape[0], :s.shape[1]] = s
    return out


def erase_lines(g):
    """朴素擦线（实测负收益，仅作对照保留）。"""
    g = g.copy()
    B = g < 150
    H, Wd = B.shape
    K = max(18, Wd // 12)
    hor = box(B, 1, K) >= K
    ver = box(B, K, 1) >= K
    m = hor | ver
    m = box(m.astype(np.int32), 5, 5) > 0
    g[m] = 255
    return g


def to_input(g):
    img = Image.fromarray(g)
    h, w = g.shape
    nw = max(1, int(round(w * 32.0 / h)))
    img = img.resize((nw, 32), Image.LANCZOS)
    c = Image.new("L", (320, 32), 255)
    c.paste(img.crop((0, 0, min(nw, 320), 32)), (0, 0))
    return np.asarray(c)


def strip_punct(s):
    keep = lambda ch: "\u4e00" <= ch <= "\u9fff"
    i, j = 0, len(s)
    while i < j and not keep(s[i]): i += 1
    while j > i and not keep(s[j - 1]): j -= 1
    return s[i:j]


truth = {}
for line in open(os.path.join(root, "truth_35.csv"), encoding="utf-8").read().splitlines()[1:]:
    p = line.split(",")
    if len(p) >= 3:
        truth[(int(p[0]), int(p[1]))] = p[2]

keys = sorted(truth)
variants = {"raw": [], "strip": [], "lines": [], "lines+strip": []}
for (r, c) in keys:
    g = np.asarray(Image.open(os.path.join(root, "cells_v2", "r%d_c%d.png" % (r, c))).convert("L"), np.uint8)
    variants["raw"].append(to_input(g))
    variants["strip"].append(to_input(g))
    variants["lines"].append(to_input(erase_lines(g)))
    variants["lines+strip"].append(to_input(erase_lines(g)))


def dec(seq):
    r, p = [], -1
    for k in seq:
        if k != 0 and k != p: r.append(chars[k])
        p = k
    return "".join(r)


def cer(a, b):
    if not a: return 0.0 if not b else 1.0
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        nd = [i]
        for j, cb in enumerate(b, 1):
            nd.append(min(d[j] + 1, nd[j - 1] + 1, d[j - 1] + (ca != cb)))
        d = nd
    return d[-1] / float(len(a))


print("== %s ==" % W)
for name, xs in variants.items():
    x = np.stack(xs).astype(np.float32)[..., None] / 255.0
    out = ext.predict(x, batch_size=35, verbose=0)
    preds = [dec(s.tolist()) for s in out.argmax(-1)]
    if "strip" in name:
        preds = [strip_punct(p) for p in preds]
    ok = 0; tot = 0.0; bad = []
    for (k, p) in zip(keys, preds):
        t = truth[k]
        ok += int(p == t); tot += cer(t, p)
        if p != t:
            bad.append("r%dc%d 真=%s 预=%s" % (k[0], k[1], t, p))
    print("%-12s 全对 %d/35  CER %.3f" % (name, ok, tot / len(keys)))
    for b in bad[:9]:
        print("    " + b)
