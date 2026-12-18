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
import json
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_def import (build_all, T, H_IN, W_IN, mem_mb,  # noqa: E402
                       other_train_pids, read_verify, append_verify, verify_path)


def build_model(C, lr):
    """结构定义在 model_def.build_all 里；这里只取「CTC 模型」和「主干」两个出口。

    两者共享同一批变量，所以把 cls_train 训练出的主干权重装进 m_bb，
    CTC 头立刻继承「认字」能力——这是绕开 CTC 从零塌缩的关键。
    """
    m_ctc, m_bb, _ = build_all(C)
    return m_ctc, m_bb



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
    ap.add_argument("--drop-empty", action="store_true",
                    help="训练池里彻底剔除空课样本（验证集仍保留）。空课=纯 blank 标签，会给「全输出 blank」持续加分")
    ap.add_argument("--init", default="", help="用 cls_train.py 产出的骨架权重初始化主干，如 cls/backbone.weights.h5")
    ap.add_argument("--log-every", type=int, default=5, help="每 N 步打一次进度（含内存/ETA），越小越密")
    ap.add_argument("--force", action="store_true",
                    help="跳过开跑前自检（已有旧权重 / 已有别的训练进程 也强行开始）")
    ap.add_argument("--stall-steps", type=int, default=300,
                    help="连续这么多步 loss 没有实质下降（<1%%）就打塌缩预警")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ---- 1. 开跑前自检：先拦住「白烧一轮」的两种起手式 ----
    bad = []
    pids = other_train_pids()
    if pids:
        lines = "\n".join("    pid %d  %s" % (p, c) for p, c in pids)
        bad.append("已有训练进程在跑，两个进程抢 CPU 只会都慢一倍：\n%s\n    -> 先 pkill -9 -f \"train[.]py\"，或加 --force" % lines)

    def epoch_files():
        return sorted([f for f in os.listdir(args.out)
                       if f.startswith("epoch_") and f.endswith(".weights.h5")])

    olds = epoch_files()
    good_olds = [f for f in olds if "_collapsed" not in f]
    if olds and not args.resume:
        bad.append("ckpt/ 里已有 %d 个旧权重（%s）：\n"
                   "    接着跑 -> 加 --resume；想从零开始 -> 先 rm 掉，或加 --force" % (
                       len(olds), ", ".join(olds[:8]) + (" ..." if len(olds) > 8 else "")))

    hist_old = read_verify(args.out)
    if args.resume:
        if olds and not good_olds:
            bad.append("旧权重全部被判定过塌缩（文件名带 _collapsed）：\n"
                       "    续跑等于把「全输出 blank」的解捡回来，请从零开始")
        elif hist_old and float(hist_old[-1].get("acc", 1.0)) <= 0.16:
            bad.append("verify.jsonl 记录的上轮验证率 %.1f%%（≈全输出空串基线）：\n"
                       "    续跑无意义，请从零开始（或加 --force 自己担）" % (100 * float(hist_old[-1]["acc"])))

    if bad and not args.force:
        print("[abort] 开跑前自检没通过：", flush=True)
        for i, b in enumerate(bad, 1):
            print("  %d) %s" % (i, b), flush=True)
        print("[abort] 确认无误要硬跑，就在命令末尾加 --force", flush=True)
        sys.exit(3)
    if bad:
        print("[force] 自检问题被 --force 忽略：", flush=True)
        for b in bad:
            print("  - " + b.splitlines()[0], flush=True)

    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    log = open(os.path.join(args.out, "train_log.txt"), "a", encoding="utf-8")

    def P(*a):
        # 每行都带墙钟时间戳（HH:MM:SS），方便和截图/系统日志对时；
        # 跨零点时靠启动那行 [boot] 的完整日期区分
        s = "[%s] %s" % (time.strftime("%H:%M:%S"), " ".join(str(x) for x in a))
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("[boot] %s  pid %d  %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), os.getpid(),
                                 " ".join(sys.argv[1:]) or "（无参数）"))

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

    model, model_bb = build_model(C, args.lr)
    P("[model] 参数量 {:,} ({:.3f}M)  线程 %d".format(model.count_params(), model.count_params() / 1e6) % args.threads)
    if args.init:
        if os.path.exists(args.init):
            model_bb.load_weights(args.init)
            P("[init] 主干已从 %s 载入（CTC 头共享同一批变量，直接继承）" % args.init)
        else:
            P("[init] 警告：%s 不存在，按随机初始化继续" % args.init)
    opt = tf.keras.optimizers.Adam(args.lr)

    start_ep = 0
    if args.resume:
        cks = sorted([f for f in os.listdir(args.out)
                      if f.startswith("epoch_") and f.endswith(".weights.h5") and "_collapsed" not in f],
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

    # ---- 2. 塌缩哨兵：先算出「全输出空串」在这套 holdout 上的得分，它就是地板 ----
    base_acc = float(is_empty[ho_idx].mean())
    P("[baseline] 全输出空串的验证率 = %.1f%%（本轮验证率不高于此 +0.5pp 即判疑似塌缩）" % (100 * base_acc))
    hist = read_verify(args.out)
    collapsed_streak = 0
    for h in reversed(hist):
        if h.get("collapsed"):
            collapsed_streak += 1
        else:
            break
    if collapsed_streak:
        P("[baseline] verify.jsonl 显示上轮已疑似塌缩，连续计数从 %d 开始" % collapsed_streak)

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
        if args.drop_empty:
            pool = pool_no_empty
        else:
            pool = pool_no_empty if ep < args.no_empty_epochs else base_pool
        lr_ep = args.lr * (0.65 ** max(0, ep - 2))       # 前几轮满速，之后逐轮衰减
        try:
            opt.learning_rate.assign(lr_ep)
        except Exception:
            tf.keras.backend.set_value(opt.learning_rate, lr_ep)
        t0 = time.time()
        run = 0.0
        nb = 0
        best = float("inf")       # 塌缩哨兵：历史最好 loss 均值
        last_drop = 0             # 上一次实质下降发生在第几步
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
            if nb % max(1, args.log_every) == 0:
                el = time.time() - t0
                sps = el / nb
                left = max(0, n_batch - nb)
                P("  ep%d step %d/%d  %5.1f%%  loss %.2f  lr %.1e  %.2fs/step  内存 %.0fMB  已用 %.1fm  剩 %.1fm  [池 %d 条]" % (
                    ep + 1, nb, n_batch, 100.0 * nb / n_batch, run / nb, lr_ep, sps,
                    mem_mb(), el / 60.0, sps * left / 60.0, len(pool)))
                # 塌缩哨兵（步级）：loss 均值长期不降就喊一声，不直接杀
                avg = run / nb
                if avg < best * 0.99:
                    best = avg
                    last_drop = nb
                elif nb - last_drop >= args.stall_steps:
                    P("[warn] 连续 %d 步 loss 无实质下降（当前均值 %.2f，最好 %.2f）—— 疑似已滑进塌缩解，"
                      "本轮末若验证率不过基线就会记一次塌缩" % (nb - last_drop, avg, best))
                    last_drop = nb
            if stop_step and step_done >= stop_step:
                P("[stop] 达到 --steps %d，本轮强制存盘" % stop_step)
                model.save_weights(os.path.join(args.out, "epoch_%d_partial.weights.h5" % (ep + 1)))
                P("[done] 用时 %.1f 分钟" % ((time.time() - t_all) / 60))
                return
        ok, tot = eval_holdout()
        acc = ok / max(1.0, float(tot))
        is_col = acc <= base_acc + 0.005
        # ---- 3. 收尾自动化：按成绩决定文件名、记账、清残件 ----
        name = "epoch_%d%s.weights.h5" % (ep + 1, "_collapsed" if is_col else "")
        model.save_weights(os.path.join(args.out, name))
        rec = {"epoch": ep + 1, "loss": round(run / max(nb, 1), 4), "acc": round(acc, 4),
               "ok": ok, "tot": tot, "base": round(base_acc, 4), "lr": lr_ep,
               "sps": round((time.time() - t0) / max(nb, 1), 3), "pool": len(pool),
               "collapsed": bool(is_col)}
        append_verify(args.out, rec)
        hist.append(rec)
        for f in os.listdir(args.out):          # 上一轮的 --steps 残件没有续跑价值，直接清
            if f.endswith("_partial.weights.h5"):
                try:
                    os.remove(os.path.join(args.out, f))
                except OSError:
                    pass
        P("[epoch %d] loss %.3f  验证整串正确 %d/%d = %.1f%%（全空基线 %.1f%%）  内存 %.0fMB  用时 %.1f 分钟  -> %s" % (
            ep + 1, run / max(nb, 1), ok, tot, 100.0 * acc, 100.0 * base_acc, mem_mb(),
            (time.time() - t0) / 60, name))
        if is_col:
            collapsed_streak += 1
            P("[塌缩] 本轮验证率没超过「全输出 blank」地板，连续第 %d 次（第 2 次就中止，别白烧下一轮）" % collapsed_streak)
        else:
            if collapsed_streak:
                P("[恢复] 验证率 %.1f%% 已越过地板，连续塌缩计数清零" % (100.0 * acc))
            collapsed_streak = 0
        if collapsed_streak >= 2:
            with open(os.path.join(args.out, "COLLAPSED.json"), "w", encoding="utf-8") as f:
                json.dump({"at_epoch": ep + 1, "streak": collapsed_streak, "recent": hist[-3:]},
                          f, ensure_ascii=False, indent=2)
            P("[中止] 连续 %d 轮停在塌缩解，本轮权重已改名 %s，不再继续烧时间。" % (collapsed_streak, name))
            P("[中止] 换阶段一：python3 cls_train.py --epochs 2  ->  train.py --init cls/backbone.weights.h5 --lr 5e-4")
            sys.exit(2)

    P("[done] 总用时 %.1f 分钟  末内存 %.0fMB" % ((time.time() - t_all) / 60, mem_mb()))
    if hist:
        best_rec = max(hist, key=lambda h: h.get("acc", 0))
        P("[summary] 轮次   loss     验证整串          全空基线")
        for h in hist[-12:]:
            P("   EP%-4s %-8.3f %d/%d = %.1f%%   %.1f%%%s" % (
                h.get("epoch", "?"), h.get("loss", 0.0), h.get("ok", 0), h.get("tot", 0),
                100 * h.get("acc", 0.0), 100 * h.get("base", 0.0),
                "   <- 塌缩" if h.get("collapsed") else ""))
        P("[summary] 最好一轮 EP%s 验证 %.1f%%；要接着训：--resume，要导出：export_tflite.py" % (
            best_rec.get("epoch", "?"), 100 * best_rec.get("acc", 0.0)))
    P("[ledger] 每轮成绩已记入 %s" % verify_path(args.out))


if __name__ == "__main__":
    main()
