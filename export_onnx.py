#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KCB-OCR 导出 ONNX（Windows 端对账用；手机端仍用 tflite）

为什么要单独导一份
  Android 侧接口被 ML Kit 替换方案钉死成 tflite/NHWC；Windows 侧主路径本来就跑
  onnxruntime（裁判模型），所以学生模型在 Windows 上用 ONNX 最省事：
  不引 tflite C DLL、不破坏零依赖。

和 tflite 那份的唯一差别
  layout：这份是 NCHW [1,1,32,320]（onnxruntime CPU 卷积内核在 NCHW 上最快）
  其余全同：同一批权重、白=1 黑=0、/255、不减均值、输出 [1,80,321] logits
  注意 W 固定 320 —— App 契约是 T=80，宽度一动态 T 就跟着变，解码会错位。

用法
  python3 export_onnx.py                                  # 随机权重，只验通路/形状/对拍
  python3 export_onnx.py --ckpt ckpt/epoch_3.weights.h5    # 正式权重
  python3 export_onnx.py --ckpt cls/backbone.weights.h5    # 只装了主干也能导（CTC 头随机）
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_def import build_all, T, H_IN, W_IN  # noqa: E402

OPSET = 13          # 13 是 onnxruntime 各版本都吃的稳妥值（上限 17）


def build_nchw_wrapper(C):
    """把 NHWC 的 m_ctc 包成 NCHW 入口，网关内转置，对外只暴露 [1,1,32,320] → [1,80,321]。"""
    import tensorflow as tf
    m_ctc, _, _ = build_all(C)
    inp = tf.keras.Input(shape=(1, H_IN, W_IN), name="img_nchw")
    x = tf.keras.layers.Lambda(lambda t: tf.transpose(t, [0, 2, 3, 1]), name="nchw2nhwc")(inp)
    out = m_ctc(x)
    return tf.keras.Model(inp, out, name="kcb_ctc_nchw"), m_ctc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="权重文件；留空=随机初始化，只验通路")
    ap.add_argument("--charset", default=os.path.join(HERE, "charset.txt"))
    ap.add_argument("--out", default=os.path.join(HERE, "onnx"), help="输出目录")
    ap.add_argument("--samples", type=int, default=32, help="对拍用的样本条数")
    ap.add_argument("--npz", default=os.path.join(HERE, "s2", "data_12k.npz"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import tensorflow as tf
    import tf2onnx
    import onnxruntime as ort

    with open(args.charset, encoding="utf-8") as f:
        charset = [l.rstrip("\n") for l in f]
    C = len(charset)

    wrapper, m_ctc = build_nchw_wrapper(C)
    print("[model] NCHW 包装层入口 %s 出口 %s  参数量 %d" % (
        wrapper.input_shape, wrapper.output_shape, wrapper.count_params()), flush=True)
    if args.ckpt:
        if not os.path.exists(args.ckpt):
            print("[fatal] 权重不存在：%s" % args.ckpt, flush=True)
            sys.exit(2)
        m_ctc.load_weights(args.ckpt)      # 骨架/CTC 权重都能吃
        print("[ckpt] 已载入 %s" % args.ckpt, flush=True)
    else:
        print("[ckpt] 未指定 --ckpt，用随机权重（只验证形状/对拍管线，不代表精度）", flush=True)

    onnx_path = os.path.join(args.out, "model.onnx")
    spec = (tf.TensorSpec([1, 1, H_IN, W_IN], tf.float32, name="img_nchw"),)
    tf2onnx.convert.from_keras(wrapper, input_signature=spec, opset=OPSET,
                               output_path=onnx_path)
    print("[onnx] opset %d 写出 %s  %.2f MB" % (
        OPSET, onnx_path, os.path.getsize(onnx_path) / 1e6), flush=True)

    # ---------------- 结构自检：形状/布局写死，写错一定在这里炸 ----------------
    import onnx
    g = onnx.load(onnx_path)
    ins = [d for d in g.graph.input]
    outs = [d for d in g.graph.output]

    def shp(v):
        return [d.dim_value if d.dim_value else d.dim_param for d in v.type.tensor_type.shape.dim]
    i_shape, o_shape = shp(ins[0]), shp(outs[0])
    print("[check] 输入 %s%s  输出 %s%s  算子数 %d" % (
        ins[0].name, i_shape, outs[0].name, o_shape, len(g.graph.node)), flush=True)
    ok = True
    if i_shape != [1, 1, H_IN, W_IN]:
        print("[fail] 输入形状应为 [1,1,%d,%d]，实际 %s（W 千万别留动态轴）" % (H_IN, W_IN, i_shape), flush=True)
        ok = False
    if o_shape != [1, T, C]:
        print("[fail] 输出形状应为 [1,%d,%d]，实际 %s" % (T, C, o_shape), flush=True)
        ok = False
    bad_ops = [n.op_type for n in g.graph.node if n.op_type in
               ("NonMaxSuppression", "Softmax", "Sigmoid") or n.domain not in ("", "ai.onnx")]
    if bad_ops:
        print("[fail] 图里不该出现的算子/域：%s" % bad_ops, flush=True)
        ok = False
    if not ok:
        sys.exit(3)

    # ---------------- 对拍：同一批图，Keras(NHWC) vs ONNXRuntime(NCHW) ----------------
    d = np.load(args.npz, allow_pickle=True)
    X, texts = d["x"], [str(t) for t in d["texts"]]
    n = min(args.samples, X.shape[0])
    sel = np.linspace(0, X.shape[0] - 1, n).astype(int)
    nhwc = (X[sel].astype(np.float32) / 255.0)[..., None]
    nchw = np.transpose(nhwc, (0, 3, 1, 2))

    ref = m_ctc.predict(nhwc, batch_size=8, verbose=0)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ikey = sess.get_inputs()[0].name
    # 图里 batch 维固定为 1（手机/电脑都是一格一格喂），逐条跑再拼起来
    got = np.concatenate([sess.run(None, {ikey: nchw[k:k + 1]})[0] for k in range(n)], axis=0)

    diff = float(np.abs(ref - got).max())
    frame_eq = float((ref.argmax(-1) == got.argmax(-1)).mean())
    print("[parity] max|Δlogit| = %.3e   argmax 逐帧一致率 = %.4f%%" % (diff, 100 * frame_eq), flush=True)

    from cell_ocr import decode
    same = 0
    for k in range(n):
        if decode(ref[k], charset)[0] == decode(got[k], charset)[0]:
            same += 1
    print("[parity] CTC 解码后字符串一致 %d/%d = %.1f%%" % (same, n, 100.0 * same / n), flush=True)

    # ---------------- meta + 样张 ----------------
    meta = {"T": T, "charset_size": C, "output_type": "logits",
            "layout": "NCHW", "input": "1x1x%dx%d" % (H_IN, W_IN), "batch": 1,
            "normalize": "/255 only; no mean/std; single-channel gray=(299R+587G+114B)/1000; white=1 black=0",
            "decode": "CTC greedy in host code; blank=0; confidence=geometric mean of char probs",
            "opset": OPSET}
    with open(os.path.join(args.out, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    # 手机端那份 meta 只有三个字段，别为了 Windows 把它改宽
    with open(os.path.join(args.out, "model_meta.android.json"), "w", encoding="utf-8") as f:
        json.dump({"T": T, "charset_size": C, "output_type": "logits"}, f, ensure_ascii=False)

    sd = os.path.join(args.out, "sample")
    os.makedirs(sd, exist_ok=True)
    k = n // 2
    np.save(os.path.join(sd, "cell_nchw.npy"), nchw[k:k + 1])
    np.save(os.path.join(sd, "cell_nhwc.npy"), nhwc[k:k + 1])
    with open(os.path.join(sd, "cell_expect.txt"), "w", encoding="utf-8") as f:
        f.write(texts[sel[k]] + "\n")
    try:
        from PIL import Image
        Image.fromarray(X[sel[k]]).save(os.path.join(sd, "cell_gray.png"))      # 补白后的 320x32 输入
    except Exception:
        pass
    print("[sample] %s  (cell_nchw.npy / cell_nhwc.npy / cell_gray.png / cell_expect.txt)" % sd, flush=True)

    if diff > 1e-3 or frame_eq < 0.999:
        print("[fail] 对拍没过：布局或算子翻译有问题，别拿去用", flush=True)
        sys.exit(4)
    print("[ok] 导出完成。Windows 侧只需读 model.onnx + model_meta.json，"
          "输入按 meta.layout 摆成 NCHW，/255 后直接喂，输出自己解码", flush=True)


if __name__ == "__main__":
    main()
