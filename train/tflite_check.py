#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 tflite 实跑真实 35 格，确认导出的模型与训练权重一致（CTC 贪心 + 首尾裁非汉字）。

用法: python3 tflite_check.py <model.tflite> [real35目录]
"""
import sys, os
import numpy as np
from PIL import Image
import tensorflow as tf

tfl, root = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "real35"
chars = [l.rstrip("\n") for l in open("charset.txt", encoding="utf-8") if l.strip()]
it = tf.lite.Interpreter(model_path=tfl)
it.allocate_tensors()
inp = it.get_input_details()[0]; out = it.get_output_details()[0]
print("输入", inp["shape"], inp["dtype"], " 输出", out["shape"])
print("量化", inp["quantization"], out["quantization"])


def to_input(g):
    img = Image.fromarray(g)
    h, w = g.shape
    nw = max(1, int(round(w * 32.0 / h)))
    img = img.resize((nw, 32), Image.LANCZOS)
    c = Image.new("L", (320, 32), 255)
    c.paste(img.crop((0, 0, min(nw, 320), 32)), (0, 0))
    return np.asarray(c)


def dec(seq):
    r, p = [], -1
    for k in seq:
        if k != 0 and k != p: r.append(chars[k])
        p = k
    return "".join(r)


def strip(s):
    keep = lambda ch: "\u4e00" <= ch <= "\u9fff"
    i, j = 0, len(s)
    while i < j and not keep(s[i]): i += 1
    while j > i and not keep(s[j - 1]): j -= 1
    return s[i:j]


def cer(a, b):
    if not a: return 0.0 if not b else 1.0
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        nd = [i]
        for j, cb in enumerate(b, 1):
            nd.append(min(d[j] + 1, nd[j - 1] + 1, d[j - 1] + (ca != cb)))
        d = nd
    return d[-1] / float(len(a))


truth = {}
for line in open(os.path.join(root, "truth_35.csv"), encoding="utf-8").read().splitlines()[1:]:
    p = line.split(",")
    if len(p) >= 3:
        truth[(int(p[0]), int(p[1]))] = p[2]

ok = 0; oks = 0; tot = 0.0; bad = []
for (r, c) in sorted(truth):
    g = np.asarray(Image.open(os.path.join(root, "cells_v2", "r%d_c%d.png" % (r, c))).convert("L"), np.uint8)
    x = to_input(g).astype(np.float32)[None, ..., None] / 255.0
    it.set_tensor(inp["index"], x); it.invoke()
    o = np.squeeze(it.get_tensor(out["index"]))
    if o.ndim == 3:
        o = o.mean(axis=0)          # (N,2,80,C) → (80,C)，与训练侧 reduce_mean(axis=1) 等价
    p = dec(o.argmax(-1).tolist()); t = truth[(r, c)]
    ok += int(p == t); oks += int(strip(p) == t); tot += cer(t, p)
    if strip(p) != t:
        bad.append("r%dc%d 真=%s 预=%s" % (r, c, t, strip(p)))
print("tflite raw    全对 %d/35  CER %.3f" % (ok, tot / 35))
print("tflite +裁标点 全对 %d/35" % oks)
for b in bad:
    print("   ", b)
