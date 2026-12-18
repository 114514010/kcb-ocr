#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KCB-OCR 共享模型定义

build_all(C) 返回三个**共享同一套权重**的模型：
  m_ctc : 主干 + CTC 头      → [B, 80, C] logits（App 用的就是这个）
  m_bb  : 主干本身           → [B, 2, 80, 96]
  m_cls : 主干 + 多标签头    → [B, C] logits（这个格子里出现了哪些字，顺序无关）

三个模型是从同一张计算图里切出来的，所以变量是同一批：
  - cls_train.py 训练 m_cls，存 m_bb 的权重到 cls/backbone.weights.h5
  - train.py 用 --init 把这份权重装进 m_bb，CTC 头就直接继承了「认字」能力

主干结构（不许动，导出 tflite 的输入输出全靠它）：
  4 个卷积块 32/48/64/96，每块 2×(3×3 + BN + ReLU) + MaxPool
  池化宽度刻意后置：block1 (2,1) 保笔画 → block2 (2,2) → block3 (2,2) → block4 (2,1)
  H 32→16→8→4→2，W 320→320→160→80→80，沿 H 均值池化得 T=80
"""
import json
import os
import numpy as np

T, H_IN, W_IN = 80, 32, 320
BB_SHAPE = (2, 80, 96)


def make_blank_bias(blank_logit=-6.0):
    """把 blank（通道 0）的偏置压到 -6，堵住 CTC「每帧输出 blank」的塌缩捷径。"""
    def _init(shape, dtype=None):
        import tensorflow as tf
        b = np.zeros(shape, np.float32)
        if len(shape) > 0 and shape[0] > 0:
            b[0] = blank_logit
        return tf.constant(b)
    return _init


def build_all(C, blank_bias=-6.0):
    import tensorflow as tf
    L = tf.keras.layers

    inp = L.Input(shape=(H_IN, W_IN, 1), name="img")

    def block(x, k, pool_w, tag):
        for i in range(2):
            x = L.Conv2D(k, 3, padding="same", use_bias=False, name="%s_conv%d" % (tag, i))(x)
            x = L.BatchNormalization(name="%s_bn%d" % (tag, i))(x)
            x = L.ReLU(name="%s_relu%d" % (tag, i))(x)
        return L.MaxPool2D(pool_size=(2, pool_w), name="%s_pool" % tag)(x)

    x = block(inp, 32, 1, "b1")     # 32x320 -> 16x320
    x = block(x, 48, 2, "b2")       # 16x320 ->  8x160
    x = block(x, 64, 2, "b3")       #  8x160 ->  4x 80
    x = block(x, 96, 1, "b4")       #  4x 80 ->  2x 80
    bb = x                          # [B, 2, 80, 96]

    # ---- CTC 头（App 接口：输出 [1,80,C] logits，不做 softmax）----
    y = L.Conv2D(C, 1, padding="same", name="logits_2d",
                 bias_initializer=make_blank_bias(blank_bias))(bb)
    y = L.Lambda(lambda t: tf.reduce_mean(t, axis=1), name="pool_h")(y)
    logits = L.Activation("linear", name="logits")(y)

    # ---- 多标签头（顺序无关，只判「哪些字出现过」）----
    z = L.GlobalAveragePooling2D(name="cls_gap")(bb)
    z = L.Dense(128, activation="relu", name="cls_fc")(z)
    cls_logits = L.Dense(C, name="cls_logits")(z)

    m_ctc = tf.keras.Model(inp, logits, name="kcb_ctc")
    m_bb = tf.keras.Model(inp, bb, name="kcb_backbone")
    m_cls = tf.keras.Model(inp, cls_logits, name="kcb_multilabel")
    return m_ctc, m_bb, m_cls


def mem_mb():
    """当前进程实际占用物理内存（VmRSS，单位 MB）；读不到返回 -1。"""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return -1.0


# ===================== 开跑前自检 + 成绩记账（两个训练脚本共用） =====================
def _ppid_chain():
    """自己的祖先进程 pid 集合（timeout / nohup / bash 包一层，它们的 cmdline 里也有脚本名）。"""
    chain, pid = set(), os.getpid()
    for _ in range(16):
        try:
            with open("/proc/%d/status" % pid) as f:
                for line in f:
                    if line.startswith("PPid:"):
                        pid = int(line.split()[1])
                        break
                else:
                    break
        except OSError:
            break
        if pid <= 1:
            break
        chain.add(pid)
    return chain


def other_train_pids():
    """找别的正在跑 train.py / cls_train.py 的 python 进程（不算自己，也不算自己的父进程）。"""
    me, chain = os.getpid(), _ppid_chain()
    out = []
    try:
        for p in os.listdir("/proc"):
            if not p.isdigit() or int(p) == me or int(p) in chain:
                continue
            try:
                with open("/proc/%s/cmdline" % p, "rb") as f:
                    cmd = f.read().decode("utf-8", "ignore").replace("\0", " ").strip()
            except OSError:
                continue
            if not cmd:
                continue
            if not os.path.basename(cmd.split()[0]).startswith("python"):
                continue
            if "train.py" in cmd or "cls_train.py" in cmd:
                out.append((int(p), cmd[:90]))
    except OSError:
        pass
    return out


def verify_path(out):
    return os.path.join(out, "verify.jsonl")


def read_verify(out):
    """读历史每轮成绩；坏行跳过。"""
    hist = []
    p = verify_path(out)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    hist.append(json.loads(line))
                except Exception:
                    pass
    return hist


def append_verify(out, rec):
    with open(verify_path(out), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
