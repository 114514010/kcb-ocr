#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KCB-OCR 训练脚本（S4）
- 结构：4 卷积块 32/48/64/96（每块两个 3×3 + BN + ReLU + 池化）→ 1×1 卷到 C → 全高池化 → [B,80,C] logits
- 损失：tf.nn.ctc_loss（blank=0），出口 logits 不做 softmax
- 分片：每次跑 --epochs 轮，每轮存 checkpoint，断了从最近 checkpoint 续

用法
  python3 train.py --epochs 1                 # 跑 1 轮，存 ckpt/epoch_1
  python3 train.py --epochs 5 --resume        # 接着跑到第 5 轮
  python3 train.py --steps 300                # 只跑 300 步，用来冒烟看 loss 降不降
  python3 train.py --threads 6                # 平板用 6 线程，小机器用 2
"""
import argparse
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T, H_IN, W_IN = 80, 32, 320


def build_model(C, lr):
    import tensorflow as tf
    L = tf.keras.layers
    inp = L.Input(shape=(H_IN, W_IN, 1), name="img")

    def block(x, k, pool_w):
        for _ in range(2):
            x = L.Conv2D(k, 3, padding="same", use_bias=False)(x)
            x = L.BatchNormalization()(x)
            x = L.ReLU()(x)
        return L.MaxPool2D(pool_size=(2, pool_w))(x)

    x = block(inp, 32, 1)      # 32x320 -> 16x320   ← 宽度先不压，保住笔画细节
    x = block(x, 48, 2)        # 16x320 ->  8x160
    x = block(x, 64, 2)        #  8x160 ->  4x 80
    x = block(x, 96, 1)        #  4x 80 ->  2x 80   → 后接 H 均值池化得 T=80
    x = L.Conv2D(C, 1, padding="same", name="logits_2d")(x)
    x = L.Lambda(lambda t: tf.reduce_mean(t, axis=1), name="pool_h")(x)
    out = L.Activation("linear", name="logits")(x)
    return tf.keras.Model(inp, out)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join(HERE, "s2", "data_12k.npz"))
    ap.add_argument("--charset", default=os.path.join(HERE, "charset.txt"))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=0, help=">0 时只跑这么多步，用于冒烟")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-empty-epochs", type=int, default=2, help="前 N 轮先不喂空课样本（课程学习，防 CTC 塌成全 blank）")
    ap.add_argument("--holdout", type=int, default=128, help="每轮在固定验证集上测整串正确率")
    ap.add_argument("--out", default=os.path.join(HERE, "ckpt"))
    ap.add_argument("--threads", type=int, default=6, help="TF 算子内并行线程数：平板 6，小机器 2")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    log = open(os.path.join(args.out, "train_log.txt"), "a", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    with open(args.charset, encoding="utf-8") as f:
        lines = [l.rstrip("\n") for l in f]
    C = len(lines)
    d = np.load(args.npz, allow_pickle=True)
    X, Y, YLEN = d["x"], d["y"], d["ylen"]

    # CTC 不接受长度 0 的标签：空课样本用「单个 blank」表示（CTC 解码后同样是空串）
    if (YLEN == 0).any():
        offs0 = np.concatenate([[0], np.cumsum(YLEN)])
        parts, lens2 = [], []
        for j in range(len(YLEN)):
            L = int(YLEN[j])
            if L == 0:
                parts.append(np.zeros(1, np.int32))
                lens2.append(1)
            else:
                parts.append(Y[offs0[j]:offs0[j + 1]])
                lens2.append(L)
        Y = np.concatenate(parts).astype(np.int32)
        YLEN = np.array(lens2, np.int32)
    N = X.shape[0]
    P("[data] %d 条  C=%d  x=%s  标签均长 %.1f  内存 %.0fMB" % (N, C, X.shape, YLEN.mean(), mem_mb()))

    model = build_model(C, args.lr)
    P("[model] 参数量 {:,} ({:.3f}M)  线程 %d".format(model.count_params(), model.count_params() / 1e6) % args.threads)
    opt = tf.keras.optimizers.Adam(args.lr)

    start_ep = 0
    if args.resume:
        cks = sorted([f for f in os.listdir(args.out) if f.startswith("epoch_") and f.endswith(".weights.h5")],
                     key=lambda s: int(s.split("_")[1].split(".")[0]))
        if cks:
            p = os.path.join(args.out, cks[-1])
            model.load_weights(p)
            start_ep = int(cks[-1].split("_")[1].split(".")[0])
            P("[resume] 从 %s 续跑，已完成 %d 轮" % (p, start_ep))

    # 标签偏移：npz 里存的是 charset 行号（1..C-1），CTC 直接用
    offs = np.concatenate([[0], np.cumsum(YLEN)]).astype(np.int64)
    is_empty = np.array([YLEN[i] == 1 and Y[offs[i]] == 0 for i in range(N)])
    P("[data] 空课样本 %d 条（%.1f%%）" % (is_empty.sum(), 100.0 * is_empty.mean()))

    # 固定验证集：从尾部取，训练全程不参与
    ho = min(args.holdout, N // 10)
    ho_idx = np.arange(N - ho, N)
    P("[holdout] %d 条（含空课 %d 条）" % (len(ho_idx), int(is_empty[ho_idx].sum())))

    def eval_holdout():
        from cell_ocr import decode
        Xh = (X[ho_idx].astype(np.float32) / 255.0)[..., None]
        pred = model.predict(Xh, batch_size=32, verbose=0)
        ok = 0
        for k, j in enumerate(ho_idx):
            tr = "".join(lines[i] for i in Y[offs[j]:offs[j + 1]] if i != 0)
            pr = decode(pred[k], lines)[0]
            ok += int(tr == pr)
        return ok, len(ho_idx)

    def batch_iter(bs, seed, pool):
        rs = np.random.default_rng(seed)
        idx = pool[rs.permutation(len(pool))]
        for i in range(0, len(idx) - bs + 1, bs):
            b = idx[i:i + bs]
            xb = (X[b].astype(np.float32) / 255.0)[..., None]
            lens = YLEN[b].astype(np.int32)
            ml = int(lens.max())
            lab = np.zeros((len(b), ml), np.int32)      # 稠密补齐，右侧补 0（blank），由 label_length 截断
            for k, j in enumerate(b):
                L = int(YLEN[j])
                lab[k, :L] = Y[offs[j]:offs[j] + L]
            yield xb, lab, lens

    # 训练池：验证集与（可选）空课样本排除在外
    base_pool = np.array([i for i in range(N) if i not in set(ho_idx.tolist())])
    pool_no_empty = base_pool[~is_empty[base_pool]]
    total_ep = start_ep + args.epochs
    stop_step = args.steps
    step_done = 0
    t_all = time.time()

    for ep in range(start_ep, int(np.ceil(total_ep))):
        pool = pool_no_empty if ep < args.no_empty_epochs else base_pool
        lr_ep = args.lr * (0.65 ** max(0, ep - 2))       # 前几轮满速，之后逐轮衰减
        try:
            opt.learning_rate.assign(lr_ep)
        except Exception:
            tf.keras.backend.set_value(opt.learning_rate, lr_ep)
        t0 = time.time()
        run = 0.0
        nb = 0
        n_batch = max(1, len(pool) // args.batch)
        P("[epoch %d] 开始  %d 步（batch %d，池 %d 条）  lr %.1e  内存 %.0fMB" % (
            ep + 1, n_batch, args.batch, len(pool), lr_ep, mem_mb()))
        for xb, lab, lens in batch_iter(args.batch, seed=1000 + ep, pool=pool):
            with tf.GradientTape() as tape:
                logits = model(xb, training=True)
                loss = tf.nn.ctc_loss(labels=lab, logits=logits,
                                      label_length=lens,
                                      logit_length=tf.fill((len(lens),), T),
                                      blank_index=0, logits_time_major=False)
                loss = tf.reduce_mean(loss)
            g = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(g, model.trainable_variables))
            run += float(loss)
            nb += 1
            step_done += 1
            if nb % 20 == 0:
                el = time.time() - t0
                sps = el / nb
                left = max(0, n_batch - nb)
                P("  ep%d step %d/%d  %5.1f%%  loss %.2f  lr %.1e  %.2fs/step  内存 %.0fMB  已用 %.1fm  剩 %.1fm  [池 %d 条]" % (
                    ep + 1, nb, n_batch, 100.0 * nb / n_batch, run / nb, lr_ep, sps,
                    mem_mb(), el / 60.0, sps * left / 60.0, len(pool)))
            if stop_step and step_done >= stop_step:
                P("[stop] 达到 --steps %d，本轮强制存盘" % stop_step)
                model.save_weights(os.path.join(args.out, "epoch_%d_partial.weights.h5" % (ep + 1)))
                P("[done] 用时 %.1f 分钟" % ((time.time() - t_all) / 60))
                return
        p = os.path.join(args.out, "epoch_%d.weights.h5" % (ep + 1))
        model.save_weights(p)
        ok, tot = eval_holdout()
        P("[epoch %d] loss %.3f  验证整串正确 %d/%d = %.1f%%  当前内存 %.0fMB  用时 %.1f 分钟" % (
            ep + 1, run / max(nb, 1), ok, tot, 100.0 * ok / tot, mem_mb(), (time.time() - t0) / 60))

    P("[done] 总用时 %.1f 分钟  末内存 %.0fMB" % ((time.time() - t_all) / 60, mem_mb()))


if __name__ == "__main__":
    main()
