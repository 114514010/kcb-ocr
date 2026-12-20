#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真格拍照退化扩增。

只对训练集格子生成变体；HOLD 里那 8 个长标签格不参与训练，只做 held-out 验收。
退化项：透视、光照渐变、反光、模糊、折痕弯线、摩尔纹、噪点、JPEG 压块。

用法: python3 aug_real.py <real35目录> <charset.txt> <输出前缀> [每格变体数=60]
产出: <前缀>_train.npz / <前缀>_hold.npz / <前缀>_sample.png
"""
import sys, os, io, random
import numpy as np
from PIL import Image, ImageFilter

root, chpath, prefix = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 60

HOLD = {(4, 1), (5, 1), (5, 2), (6, 3), (7, 5), (3, 5), (5, 5), (4, 3)}
cells, truth = os.path.join(root, "cells_v2"), os.path.join(root, "truth_35.csv")

chars = [l.rstrip("\n") for l in open(chpath, encoding="utf-8")]
chars = [c for c in chars if c != ""]
idx = {c: i for i, c in enumerate(chars)}

rows = []
for line in open(truth, encoding="utf-8").read().splitlines()[1:]:
    p = line.split(",")
    if len(p) < 3:
        continue
    rows.append((int(p[0]), int(p[1]), p[2]))


def degrade(im, rng):
    img = Image.fromarray(im).convert("L")
    w, h = img.size
    if rng.random() < 0.8:
        d = 0.05
        pts = [(rng.uniform(-d, d) * w, rng.uniform(-d, d) * h) for _ in range(4)]
        (x0, y0), (x1, y1), (x2, y2), (x3, y3) = pts
        src = [(0, 0), (w, 0), (w, h), (0, h)]
        dst = [(x0, y0), (x1 + w, y1), (x2 + w, y2), (x3, y3 + h)]
        A = []; B = []
        for (X, Y), (sx, sy) in zip(dst, src):
            A.append([X, Y, 1, 0, 0, 0, -sx * X, -sx * Y]); B.append(sx)
            A.append([0, 0, 0, X, Y, 1, -sy * X, -sy * Y]); B.append(sy)
        try:
            co = np.linalg.solve(np.array(A, np.float64), np.array(B, np.float64))
            img = img.transform((w, h), Image.PERSPECTIVE, tuple(co), Image.BICUBIC, fillcolor=255)
        except Exception:
            pass
    a = np.asarray(img, np.float32)
    gx = rng.uniform(-0.30, 0.30); gy = rng.uniform(-0.20, 0.20)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = 1.0 + gx * (xx / w - 0.5) * 2 + gy * (yy / h - 0.5) * 2
    a = a * np.clip(ramp, 0.5, 1.6)
    if rng.random() < 0.45:
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(0.25, 0.55) * max(w, h)
        m = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))) * rng.uniform(15, 55)
        a = a + m
    a = np.clip(a + rng.uniform(-25, 20), 0, 255)
    img = Image.fromarray(a.astype(np.uint8))
    if rng.random() < 0.7:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.1)))
    a = np.asarray(img, np.float32)
    # 折痕/弯线：弯掉的表格线横穿字，真实件里最常见也最致命
    if rng.random() < 0.55:
        amp = rng.uniform(0.06, 0.22) * h
        ph = rng.uniform(0, 6.28)
        th = rng.uniform(4, 11)
        dark = rng.uniform(60, 150)
        xs = np.arange(w, dtype=np.float32)
        cy = h * 0.55 + amp * np.sin(2 * np.pi * (xs / max(w, 1)) * rng.uniform(0.6, 1.4) + ph) \
            + rng.uniform(-0.12, 0.12) * h
        for x in range(w):
            y = cy[x]
            y0 = int(max(0, y - th / 2)); y1 = int(min(h, y + th / 2 + 1))
            if y1 > y0:
                a[y0:y1, x] = np.minimum(a[y0:y1, x], dark)
    if rng.random() < 0.35:
        f = rng.uniform(0.5, 2.0); ph2 = rng.uniform(0, 6.28)
        a = a + 7 * np.sin(2 * np.pi * f * xx / w * 6 + ph2)
    a = a + np.random.normal(0, rng.uniform(0, 5), a.shape)
    a = np.clip(a, 0, 255).astype(np.uint8)
    if rng.random() < 0.85:
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, "JPEG", quality=int(rng.uniform(30, 80)))
        buf.seek(0)
        a = np.asarray(Image.open(buf).convert("L"), np.uint8)
    return a


def to_input(im):
    img = Image.fromarray(im).convert("L")
    w, h = img.size
    nw = max(1, int(round(w * (32.0 / h))))
    img = img.resize((nw, 32), Image.LANCZOS)
    c = Image.new("L", (320, 32), 255)
    c.paste(img.crop((0, 0, min(nw, 320), 32)), (0, 0))
    return np.asarray(c, np.uint8)


def pack(items, path, seed):
    rng = random.Random(seed)
    xs, ys, lens, texts, offs = [], [], [], [], []
    for (r, c, t) in items:
        p = os.path.join(cells, "r%d_c%d.png" % (r, c))
        if not os.path.exists(p):
            continue
        base = np.asarray(Image.open(p).convert("L"), np.uint8)
        seq = [idx[ch] for ch in t if ch in idx]
        if len(seq) == 0:
            continue
        n_k = N * (2 if len(t) >= 4 else 1)
        for k in range(n_k):
            xs.append(to_input(degrade(base, rng)) if k else to_input(base))
            ys.extend(seq); lens.append(len(seq)); texts.append(t); offs.append(len(ys))
    np.savez_compressed(path, x=np.stack(xs), y=np.array(ys, np.int32),
                        ylen=np.array(lens, np.int32), texts=np.array(texts),
                        offs=np.array(offs, np.int32))
    print("[ok] %s  %d 条" % (path, len(xs)))
    return np.stack(xs)


tr = [t for t in rows if (t[0], t[1]) not in HOLD]
ho = [t for t in rows if (t[0], t[1]) in HOLD]
print("训练格 %d / held-out %d" % (len(tr), len(ho)))
pack(tr, prefix + "_train.npz", 7)
pack(ho, prefix + "_hold.npz", 11)

rng = random.Random(3)
sel = [t for t in tr if os.path.exists(os.path.join(cells, "r%d_c%d.png" % (t[0], t[1])))][:5]
W, Hn = 320, 32
canvas = Image.new("L", (W * 2 + 8, (Hn + 4) * len(sel) + 4), 255)
for i, (r, c, t) in enumerate(sel):
    base = np.asarray(Image.open(os.path.join(cells, "r%d_c%d.png" % (r, c))).convert("L"), np.uint8)
    canvas.paste(Image.fromarray(to_input(base)), (2, 4 + i * (Hn + 4)))
    canvas.paste(Image.fromarray(to_input(degrade(base, rng))), (W + 6, 4 + i * (Hn + 4)))
canvas.save(prefix + "_sample.png")
print("[ok] %s_sample.png" % prefix)
