#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KCB-OCR 单格推理与评测（S3 前处理复刻 + S6 评测）
前处理严格对齐 CellOcr.java：
  灰度 (299R+587G+114B)/1000 → 等比缩到高 32 → 左对齐补白到宽 320 → /255（白=1 黑=0，不反色）

用法
  # 1) 对真实格跑一遍，出 predictions.csv
  python3 cell_ocr.py eval --ckpt ckpt/epoch_5.weights.h5 --cells <cells_dir> --truth <truth.csv>
  # 2) 用 tflite 跑单张图（验量化后是否一致）
  python3 cell_ocr.py one --tflite out/model.tflite --img some.png
"""
import argparse
import csv
import os
import sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
T, H_IN, W_IN = 80, 32, 320


def load_charset(p):
    with open(p, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f]


def to_input(img_l):
    """等价 Java 前处理。输入 PIL 'L' 图或 np uint8。"""
    a = np.asarray(img_l if not isinstance(img_l, np.ndarray) else Image.fromarray(img_l), np.uint8)
    h, w = a.shape
    nw = max(1, int(round(w * H_IN / h)))
    im = Image.fromarray(a).resize((nw, H_IN), Image.BILINEAR)
    arr = np.asarray(im, np.float32) / 255.0
    out = np.ones((H_IN, W_IN), np.float32)
    out[:, :min(nw, W_IN)] = arr[:, :min(nw, W_IN)]
    return out


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def decode(logits, chars):
    """logits: [T, C] → (text, confidence)。CTC 贪心：逐帧 argmax → 去重 → 去 blank(0)。"""
    p = softmax(logits.astype(np.float64))
    idx = p.argmax(axis=-1)
    conf = p.max(axis=-1)
    out, confs, prev = [], [], -1
    for t, k in enumerate(idx):
        if k != prev and k != 0:
            out.append(chars[k] if k < len(chars) else "?")
            confs.append(float(conf[t]))
        prev = k
    if not out:
        return "", float(conf.mean()) if len(conf) else 1.0
    return "".join(out), float(np.exp(np.mean(np.log(np.maximum(confs, 1e-8)))))


def build_keras(C):
    import tensorflow as tf
    from train import build_model
    return build_model(C, 1e-3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "one", "strip48"])
    ap.add_argument("--charset", default=os.path.join(HERE, "charset.txt"))
    ap.add_argument("--ckpt")
    ap.add_argument("--tflite")
    ap.add_argument("--cells")
    ap.add_argument("--truth")
    ap.add_argument("--img")
    ap.add_argument("--out", default=os.path.join(HERE, "s6"))
    ap.add_argument("--pred-out", default=None)
    args = ap.parse_args()

    chars = load_charset(args.charset)
    C = len(chars)
    os.makedirs(args.out, exist_ok=True)

    infer = None
    if args.tflite:
        import tensorflow as tf
        it = tf.lite.Interpreter(model_path=args.tflite, num_threads=2)
        it.allocate_tensors()
        ind = it.get_input_details()[0]
        outd = it.get_output_details()[0]
        q_in = ind["quantization_parameters"]
        q_out = outd["quantization_parameters"]

        def infer(x):                                    # x: [32,320] float 0..1
            xi = x[None, ..., None].astype(np.float32)
            if ind["dtype"] == np.int8:
                s, z = q_in["scales"][0], q_in["zero_points"][0]
                xi = np.clip(np.round(xi / s + z), -128, 127).astype(np.int8)
            it.set_tensor(ind["index"], xi)
            it.invoke()
            o = it.get_tensor(outd["index"])[0]
            if outd["dtype"] == np.int8:
                s, z = q_out["scales"][0], q_out["zero_points"][0]
                o = (o.astype(np.float32) - z) * s
            return o.astype(np.float32)
    else:
        import tensorflow as tf
        m = build_keras(C)
        if args.ckpt:
            m.load_weights(args.ckpt)
        infer = lambda x: m.predict(x[None, ..., None], verbose=0)[0]

    if args.cmd == "one":
        a = np.asarray(Image.open(args.img).convert("L"), np.uint8)
        x = to_input(a)
        logits = infer(x)
        t, c = decode(logits, chars)
        print("text=%r  confidence=%.4f  logits %s" % (t, c, logits.shape))

    elif args.cmd == "eval":
        rows = list(csv.DictReader(open(args.truth, encoding="utf-8")))
        preds, ok, n = [], 0, 0
        conf_list = []
        for r in rows:
            rn, cn = int(r["row"]), int(r["col"])
            truth = (r.get("text") or "").strip()
            p = os.path.join(args.cells, "r%d_c%d.png" % (rn, cn))
            if not os.path.exists(p):
                continue
            a = np.asarray(Image.open(p).convert("L"), np.uint8)
            t, c = decode(infer(to_input(a)), chars)
            hit = (t == truth)
            ok += int(hit)
            n += 1
            conf_list.append((c, hit))
            preds.append({"row": rn, "col": cn, "text": t, "confidence": round(c, 4),
                          "truth": truth, "ok": int(hit)})
        po = args.pred_out or os.path.join(args.out, "predictions.csv")
        with open(po, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["row", "col", "text", "confidence", "truth", "ok"])
            w.writeheader()
            w.writerows(preds)
        print("整串正确 %d/%d = %.1f%%" % (ok, n, 100.0 * ok / max(n, 1)))
        # 分档统计 + 错例召回
        hi = [(c, h) for c, h in conf_list if c >= 0.90]
        mid = [(c, h) for c, h in conf_list if 0.60 <= c < 0.90]
        lo = [(c, h) for c, h in conf_list if c < 0.60]
        bad_hi = sum(1 for c, h in hi if not h)
        print("高置信(>=0.90) %d 条，其中错 %d 条  ← 这是真正的灾难项" % (len(hi), bad_hi))
        print("中置信(0.60~0.90) %d 条，其中错 %d 条（被标黄，用户可核）" % (len(mid), sum(1 for c, h in mid if not h)))
        print("低置信(<0.60) %d 条，其中错 %d 条（被标红）" % (len(lo), sum(1 for c, h in lo if not h)))
        print("写出", po)
        for p in preds:
            if not p["ok"]:
                print("  错: r%d_c%d  真值=%r  预测=%r  置信=%.3f" % (p["row"], p["col"], p["truth"], p["text"], p["confidence"]))

    elif args.cmd == "strip48":
        # 48 格按 layout 剥离成正文 35 格，只做文件搬运，便于目检
        src = args.cells
        dst = os.path.join(args.out, "cells35_from48")
        os.makedirs(dst, exist_ok=True)
        k = 0
        for r in range(2, 9):
            for c in range(2, 7):
                p = os.path.join(src, "r%d_c%d.png" % (r, c))
                if os.path.exists(p):
                    Image.open(p).save(os.path.join(dst, "r%d_c%d.png" % (r - 1, c - 1)))
                    k += 1
        print("剥离出 %d 格 → %s（坐标已换成 truth 口径 i=r-1, j=c-1）" % (k, dst))


if __name__ == "__main__":
    main()
