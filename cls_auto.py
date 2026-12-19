#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KCB-OCR 分类预训练「自动修正版」（cls_auto.py）

和 cls_train.py 的区别
  1. 判据不再写死在 logit>0 上。每轮结束先在固定 holdout 上扫一遍阈值 τ，
     用**最佳 τ 下的 F1** 当成绩——工作点偏了不算失败，偏了可以挪回来。
  2. 会自己修（每轮结束看一次，改完下一轮立刻生效）：
       · 召回 < 0.15（几乎不敢点亮）              → pos_weight ×1.5，上限 80
       · 精确 < 0.05 且召回 > 0.5（遍地乱点）      → pos_weight ÷1.5，下限 10
       · 连续 2 轮 F1 提升 < 1 个百分点（到平台）  → lr ×0.5，下限 1e-5
     永远不会因为「这轮看起来是常数解」就退出——那正是上一版误杀的地方。
     阈值 τ 负责把工作点挪回来，pos_weight 只在召回/精确出现极端迹象时才动，
     所以不会出现「pw 越调越极端」的死循环。
  3. 每轮都存一份主干权重（auto/bb_epN.weights.h5）与一份整模型权重
     （auto/full_epN.weights.h5），历史最佳另存 best/full_best 两版。
     整模型权重带分类头，--resume 优先用它——否则头会从随机初始化重来一遍。

头结构与 CTC 头同构（Conv2D(C,1) → 沿高平均 → 沿时间取最大，去掉 blank 通道），
所以训练它等于在给 CTC 的输出层热身；主干权重照旧喂 train.py --init。

用法
  python3 cls_auto.py --max-minutes 600            # 跑 10 小时，自己修自己
  python3 cls_auto.py --resume --max-minutes 300   # 接着上次的 pw/lr/轮次继续
  python3 cls_auto.py --steps-per-epoch 20 --max-minutes 3   # 冒烟，看控制器动不动
"""
import argparse
import json
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_def import build_all, mem_mb, other_train_pids  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join(HERE, "s2", "data_12k.npz"))
    ap.add_argument("--charset", default=os.path.join(HERE, "charset.txt"))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos-weight", type=float, default=30.0, help="起始正样本权重（默认 30，控制器会在 10~80 间自动挪）")
    ap.add_argument("--max-minutes", type=float, default=600.0, help="跑够这么多分钟就收工（默认 10 小时）")
    ap.add_argument("--holdout", type=int, default=128)
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="0=按池子大小算满一轮；>0 时每轮只跑这么多步（冒烟用）")
    ap.add_argument("--out", default=os.path.join(HERE, "cls_auto"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    busy = [p for p, _ in other_train_pids()]
    if busy and not args.force:
        print("[abort] 已有训练进程在跑（pid %s），先 pkill 或加 --force" % busy, flush=True)
        sys.exit(3)

    logf = open(os.path.join(args.out, "auto.log"), "a", encoding="utf-8")

    def P(*a):
        s = "[%s] %s" % (time.strftime("%H:%M:%S"), " ".join(str(x) for x in a))
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    P("[boot] %s  pid %d  %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), os.getpid(),
                                 " ".join(sys.argv[1:]) or "（无参数）"))

    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    L = tf.keras.layers

    lines = [l.rstrip("\n") for l in open(args.charset, encoding="utf-8")]
    C = len(lines)
    ch2i = {c: i for i, c in enumerate(lines)}
    d = np.load(args.npz, allow_pickle=True)
    X = d["x"]
    texts = [str(t) for t in d["texts"]]
    N = X.shape[0]

    YM = np.zeros((N, C - 1), np.float32)          # 去掉 blank 通道，只判「出现过哪些字」
    nchar = np.zeros(N, np.int32)
    for i, t in enumerate(texts):
        seen = set()
        for ch in t:
            j = ch2i.get(ch)
            if ch.isspace() or j is None or j == 0:
                continue
            seen.add(j - 1)
        for j in seen:
            YM[i, j] = 1.0
        nchar[i] = len(seen)
    p_pos = float(YM.mean())
    P("[data] %d 条  C=%d（判 %d 类）  x=%s  每格平均 %.1f 个字  空课 %d 条  内存 %.0fMB" % (
        N, C, C - 1, X.shape, nchar.mean(), int((nchar == 0).sum()), mem_mb()))

    # 主干 + 与 CTC 同构的头（Conv(C,1) → 沿高平均 → 沿时间最大）
    _, m_bb, _ = build_all(C)
    inp, bb = m_bb.input, m_bb.output
    y = L.Conv2D(C, 1, padding="same", name="auto_logits_2d")(bb)
    y = L.Lambda(lambda t: tf.reduce_mean(t, axis=1), name="auto_pool_h")(y)      # [B,80,C]
    y = L.Lambda(lambda t: tf.reduce_max(t[:, :, 1:], axis=1), name="auto_pool_t")(y)  # [B,C-1]
    m = tf.keras.Model(inp, y, name="kcb_auto_cls")
    P("[model] 头=Conv(C,1)+沿高平均+沿时间最大（与 CTC 头同构）  参数量 {:,}（主干 {:,}）  线程 %d".format(
        m.count_params(), m_bb.count_params()) % args.threads)

    ho = min(args.holdout, N // 10)
    ho_idx = np.arange(N - ho, N)
    pool = np.array([i for i in range(N) if i not in set(ho_idx.tolist())])
    Xh = (X[ho_idx].astype(np.float32) / 255.0)[..., None]
    gth = YM[ho_idx] > 0.5
    n_gt = int(gth.sum())
    emp = gth.sum(axis=1) == 0
    P("[holdout] %d 条（含空课 %d 条，真值正位 %d）  训练池 %d 条" % (ho, int(emp.sum()), n_gt, len(pool)))

    TAU = np.arange(-8.0, 8.001, 0.25)

    def score_holdout():
        lg = np.concatenate([m(Xh[i:i + 32], training=False).numpy() for i in range(0, ho, 32)])
        best = (-1.0, 0.0, 0.0, 0.0, 0, 0)
        for tau in TAU:
            pr = lg > tau
            tp = int((pr & gth).sum())
            npr = int(pr.sum())
            prec = tp / npr if npr else 0.0
            rec = tp / n_gt if n_gt else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            exact = int((pr == gth).all(axis=1).sum())
            if f1 > best[0]:
                best = (f1, float(tau), prec, rec, npr, exact)
        # 若全 τ 都点不出正位（f1 恒 0），best[0] 仍是 -1 → 归零处理
        if best[0] < 0:
            best = (0.0, 0.0, 0.0, 0.0, 0, int(emp.sum()))
        return best

    opt = tf.keras.optimizers.Adam(args.lr)
    rec_path = os.path.join(args.out, "auto.jsonl")
    pw = args.pos_weight
    lr = args.lr
    start_ep = 0
    best_f1 = -1.0
    plateau = 0
    if args.resume and os.path.exists(rec_path):
        hist = [json.loads(l) for l in open(rec_path, encoding="utf-8") if l.strip()]
        if hist:
            last = hist[-1]
            start_ep = int(last.get("epoch", 0))
            pw = float(last.get("pw_next", pw))
            lr = float(last.get("lr_next", lr))
            best_f1 = float(max(h.get("best_f1", -1) for h in hist))
            plateau = int(last.get("plateau_next", 0))
            wp = os.path.join(args.out, "bb_ep%d.weights.h5" % start_ep)
            wf = os.path.join(args.out, "full_ep%d.weights.h5" % start_ep)
            if os.path.exists(wf):
                m.load_weights(wf)
                P("[resume] 从 %s 续跑（含分类头；已完成 %d 轮，best F1 %.3f，pw %.1f，lr %.1e）" % (
                    os.path.basename(wf), start_ep, best_f1, pw, lr))
            elif os.path.exists(wp):
                m_bb.load_weights(wp)
                P("[resume] 从 %s 续跑（只有主干，分类头重训；已完成 %d 轮，best F1 %.3f，pw %.1f，lr %.1e）" % (
                    os.path.basename(wp), start_ep, best_f1, pw, lr))
            else:
                P("[resume] 记录里有 %d 轮但找不到 %s，从零开始" % (start_ep, os.path.basename(wp)))
                start_ep = 0

    P("[start] pw=%.1f  lr=%.1e  batch=%d  max %.0f 分钟；判据=holdout 最佳 τ 下的 F1" % (
        pw, lr, args.batch, args.max_minutes))

    ep = start_ep
    t_all = time.time()
    rng = np.random.default_rng(1000 + ep)
    while (time.time() - t_all) / 60.0 < args.max_minutes:
        ep += 1
        lr_ep = lr
        try:
            opt.learning_rate.assign(lr_ep)
        except Exception:
            tf.keras.backend.set_value(opt.learning_rate, lr_ep)
        idx = pool[rng.permutation(len(pool))]
        n_batch = args.steps_per_epoch or (len(idx) // args.batch)
        t0 = time.time()
        run = 0.0
        nb = 0
        P("[epoch %d] 开始  %d 步（batch %d，池 %d 条）  lr %.1e  pw %.1f  内存 %.0fMB" % (
            ep, n_batch, args.batch, len(pool), lr_ep, pw, mem_mb()))
        for i in range(0, n_batch * args.batch, args.batch):
            b = idx[i:i + args.batch]
            if len(b) < 2:
                continue
            xb = (X[b].astype(np.float32) / 255.0)[..., None]
            with tf.GradientTape() as tape:
                lg = m(xb, training=True)
                loss = tf.reduce_mean(tf.nn.weighted_cross_entropy_with_logits(
                    labels=YM[b], logits=lg, pos_weight=pw))
            g = tape.gradient(loss, m.trainable_variables)
            opt.apply_gradients(zip(g, m.trainable_variables))
            run += float(loss)
            nb += 1
            if nb % max(1, args.log_every) == 0:
                el = time.time() - t0
                sps = el / nb
                left = max(0, n_batch - nb)
                P("  ep%d step %d/%d  %5.1f%%  loss %.4f  lr %.1e  %.2fs/step  内存 %.0fMB  已用 %.1fm  剩 %.1fm" % (
                    ep, nb, n_batch, 100.0 * nb / n_batch, run / nb, lr_ep, sps,
                    mem_mb(), el / 60.0, sps * left / 60.0))
            if (time.time() - t_all) / 60.0 >= args.max_minutes:
                P("[stop] 到时间上限 %.0f 分钟，本轮提前收尾" % args.max_minutes)
                break

        m_bb.save_weights(os.path.join(args.out, "bb_ep%d.weights.h5" % ep))
        m.save_weights(os.path.join(args.out, "full_ep%d.weights.h5" % ep))
        f1, tau, prec, rec, npr, exact = score_holdout()
        loss_ep = run / max(nb, 1)

        # ---------------- 自动修正 ----------------
        fixes = []
        pw_next, lr_next, plateau_next = pw, lr, plateau
        # 阈值 τ 已经负责「把工作点挪回来」，所以 pw 只按召回/精确的**极端迹象**动，
        # 并且始终留在 [10, 80] 这个不死不爆的带里：
        #   召回太低（<0.15）→ 模型不敢点亮，pw 加大，给正样本更多梯度
        #   精确太低且召回不低（P<0.05 且 R>0.5）→ 遍地乱点，pw 减小
        if rec < 0.15:
            pw_next = min(80.0, pw * 1.5)
            if pw_next > pw + 1e-9:
                fixes.append("召回只有 %.2f（几乎不敢点亮）→ pw %.1f → %.1f" % (rec, pw, pw_next))
        elif prec < 0.05 and rec > 0.5:
            pw_next = max(10.0, pw / 1.5)
            if pw_next < pw - 1e-9:
                fixes.append("精确只有 %.3f 且召回 %.2f（遍地乱点）→ pw %.1f → %.1f" % (
                    prec, rec, pw, pw_next))
        if f1 > best_f1 + 0.01:
            best_f1 = f1
            plateau_next = 0
            m_bb.save_weights(os.path.join(args.out, "best.weights.h5"))
            m.save_weights(os.path.join(args.out, "full_best.weights.h5"))
            fixes.append("刷新最佳，存 best.weights.h5")
        else:
            plateau_next = plateau + 1
            if plateau_next >= 2:
                lr_next = lr * 0.5
                plateau_next = 0
                fixes.append("连续 2 轮 F1 没涨 → lr %.1e → %.1e" % (lr, lr_next))
        if lr_next < 1e-5:
            fixes.append("lr 已到 1e-5 地板，保持不再降")
            lr_next = 1e-5

        P("[epoch %d] loss %.4f  ★最佳τ=%+.2f  F1 %.3f  P %.3f  R %.3f  点亮 %d/真值 %d  字集合全对 %d/%d  内存 %.0fMB  用时 %.1f 分钟" % (
            ep, loss_ep, tau, f1, prec, rec, npr, n_gt, exact, ho, mem_mb(), (time.time() - t0) / 60))
        for fx in fixes:
            P("  [自动修正] " + fx)
        with open(rec_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": ep, "loss": round(loss_ep, 4), "best_f1": round(f1, 4),
                                "tau": tau, "prec": round(prec, 4), "rec": round(rec, 4),
                                "n_pred": npr, "n_gt": n_gt, "exact": exact, "tot": ho,
                                "pw": round(pw, 2), "lr": lr_ep, "pw_next": round(pw_next, 2),
                                "lr_next": lr_next, "plateau_next": plateau_next,
                                "fixes": fixes, "secs": round(time.time() - t0, 1)},
                               ensure_ascii=False) + "\n")
        pw, lr = pw_next, lr_next
        plateau = plateau_next

    P("[done] 共 %d 轮  用时 %.1f 分钟  最佳 F1 %.3f  best=auto/best.weights.h5" % (
        ep - start_ep, (time.time() - t_all) / 60, best_f1))
    P("[next] 主干预训练产物在 %s；要接着跑加 --resume" % args.out)


if __name__ == "__main__":
    main()
