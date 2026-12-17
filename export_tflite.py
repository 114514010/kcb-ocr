#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KCB-OCR 导出三件套（S5）
model.tflite（int8 全整型）+ charset.txt + model_meta.json

用法
  python3 export_tflite.py --ckpt ckpt/epoch_10.weights.h5 --out out
"""
import argparse
import json
import os
import shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T, H_IN, W_IN = 80, 32, 320


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--npz", default=os.path.join(HERE, "s2", "data_12k.npz"))
    ap.add_argument("--charset", default=os.path.join(HERE, "charset.txt"))
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from train import build_model

    chars = [l.rstrip("\n") for l in open(args.charset, encoding="utf-8")]
    C = len(chars)
    m = build_model(C, 1e-3)
    m.load_weights(args.ckpt)
    print("[load] %s  参数量 {:,}".format(m.count_params()) % os.path.basename(args.ckpt))

    d = np.load(args.npz, allow_pickle=True)
    X = d["x"][:120].astype(np.float32) / 255.0

    def rep():
        for i in range(len(X)):
            yield [X[i][None, :, :, None]]

    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl = conv.convert()
    p_tfl = os.path.join(args.out, "model.tflite")
    open(p_tfl, "wb").write(tfl)
    size_mb = len(tfl) / 1024 / 1024
    print("[tflite] %.3f MB  (冒烟线 <3MB: %s)" % (size_mb, "通过" if size_mb < 3 else "不通过"))

    shutil.copy(args.charset, os.path.join(args.out, "charset.txt"))
    meta = {"T": T, "charset_size": C, "output_type": "logits",
            "input_shape": [1, H_IN, W_IN, 1],
            "note": "int8 in/out；App 侧逐帧减 max 再 exp 做 softmax"}
    json.dump(meta, open(os.path.join(args.out, "model_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("[meta] %s" % meta)

    # 一致性校验：同一张图，tf 与 tflite 出的字必须一样
    it = tf.lite.Interpreter(model_path=p_tfl, num_threads=2)
    it.allocate_tensors()
    ind, outd = it.get_input_details()[0], it.get_output_details()[0]
    print("[io] in %s %s | out %s %s" % (ind["shape"], ind["dtype"], outd["shape"], outd["dtype"]))
    assert list(ind["shape"]) == [1, H_IN, W_IN, 1], "输入形状不符"
    assert list(outd["shape"]) == [1, T, C], "输出形状不符"

    from cell_ocr import decode
    qs, qz = ind["quantization_parameters"]["scales"][0], ind["quantization_parameters"]["zero_points"][0]
    os_, oz = outd["quantization_parameters"]["scales"][0], outd["quantization_parameters"]["zero_points"][0]
    same = 0
    for i in range(20):
        x = X[i][None, :, :, None].astype(np.float32)
        ks = decode(m.predict(x, verbose=0)[0], chars)
        xi = np.clip(np.round(x / qs + qz), -128, 127).astype(np.int8)
        it.set_tensor(ind["index"], xi)
        it.invoke()
        o = (it.get_tensor(outd["index"])[0].astype(np.float32) - oz) * os_
        ts = decode(o, chars)
        same += int(ks[0] == ts[0])
        if i < 3:
            print("   tf=%r  tflite=%r" % (ks[0], ts[0]))
    print("[一致性] 前 20 张 tf 与 tflite 同字 %d/20" % same)
    print("[done] 三件套在 %s" % args.out)


if __name__ == "__main__":
    main()
