#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KCB-OCR 阶段一：多标签分类预训练（治 CTC 塌缩的第一步）

做什么
  输入还是那张 32×320 的格子图，输出 C=321 维 sigmoid：
  这一格里「出现过哪些字」（顺序无关，重复字只算一次；空格目标是全 0）。
  它不像 CTC 那样天生偏向「什么都不输出」，但正位只占 0.8%，pos_weight 配小了
  照样会退化成「全押负」（tp=0，还白拿空课满分）。所以：pos_weight 默认按 (1-p)/p
  自动算（≈126），任一轮 tp=0 直接判退化、存 _degenerate 权重、exit 2。

产物
  cls/backbone.weights.h5     主干权重（train.py --init 直接吃这个）
  cls/cls_epoch_N.weights.h5  每个 epoch 的完整分类模型权重（可 --resume）
  cls/train_log.txt           干净进度日志（每行带 HH:MM:SS 时间戳）

用法
  python3 cls_train.py --steps 20                 # 冒烟，看 loss 降不降、单步多快
  python3 cls_train.py --epochs 3 --lr 1e-3       # 正式跑 3 轮
  python3 cls_train.py --epochs 3 --resume        # 从最近的 epoch 文件续跑
"""
import argparse
import json
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_def import (build_all, mem_mb, T, H_IN, W_IN,  # noqa: E402
                       other_train_pids, append_verify)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join(HERE, "s2", "data_12k.npz"))
    ap.add_argument("--charset", default=os.path.join(HERE, "charset.txt"))
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=0, help=">0 时只跑这么多步，用于冒烟")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--holdout", type=int, default=128)
    ap.add_argument("--pos-weight", type=float, default=0.0,
                    help="正样本加权；0=按数据自动算 (1-p)/p（本数据集约 120）。写死 5 会退化成常数解")
    ap.add_argument("--out", default=os.path.join(HERE, "cls"))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--force", action="store_true", help="跳过开跑前自检（已有旧权重 / 已有别的训练进程 也强行开始）")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ---- 1. 开跑前自检：别人在跑就别抢 CPU，有旧权重就别静默覆盖 ----
    busy = [p for p, _ in other_train_pids()]
    olds = sorted([f for f in os.listdir(args.out)
                   if f.startswith("cls_epoch_") and f.endswith(".weights.h5")
                   and "_partial" not in f and "_degenerate" not in f])
    bad = []
    if busy:
        bad.append("已有训练进程在跑（pid %s）：先 pkill -9 -f \"train[.]py\"" % ", ".join(str(p) for p in busy))
    if olds and not args.resume:
        bad.append("cls/ 里已有 %d 个旧权重（%s）：接着跑加 --resume，要从零开始先删或加 --force" % (
            len(olds), ", ".join(olds[:6])))
    if bad and not args.force:
        print("[abort] 开跑前自检没通过：", flush=True)
        for b in bad:
            print("  - " + b, flush=True)
        print("[abort] 确认要硬跑就在命令末尾加 --force", flush=True)
        sys.exit(3)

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
    ch2i = {ch: i for i, ch in enumerate(lines)}

    d = np.load(args.npz, allow_pickle=True)
    X = d["x"]
    texts = [str(t) for t in d["texts"]]
    N = X.shape[0]

    # 多标签目标：这一格出现过哪些字（空格忽略，重复只记一次）
    YM = np.zeros((N, C), np.float32)
    nchar = np.zeros(N, np.int32)
    unknown = {}
    for i, t in enumerate(texts):
        seen = set()
        for ch in t:
            if ch.isspace():
                continue
            j = ch2i.get(ch)
            if j is None:
                unknown[ch] = unknown.get(ch, 0) + 1
                continue
            if j not in seen:
                seen.add(j)
                YM[i, j] = 1.0
        nchar[i] = len(seen)
    P("[data] %d 条  C=%d  x=%s  每格平均 %.1f 个字  空课 %d 条  内存 %.0fMB" % (
        N, C, X.shape, nchar.mean(), int((nchar == 0).sum()), mem_mb()))
    if unknown:
        P("[warn] 字表外的字（已忽略）：%s" % " ".join(list(unknown)[:20]))
    # 正位占比极低（0.8%），pos_weight 必须按 (1-p)/p 配平，否则模型付极小代价就能全押负
    p_pos = float(YM.mean())
    auto_w = min(150.0, max(1.0, (1.0 - p_pos) / max(p_pos, 1e-6)))
    pw = args.pos_weight if args.pos_weight and args.pos_weight > 0 else auto_w
    P("[loss] 正位占比 %.4f%%（每格平均 %.1f 个字）  pos_weight = %.1f%s  负/正 = %.1f" % (
        100 * p_pos, nchar.mean(), pw, "" if args.pos_weight else "（自动）",
        (1 - p_pos) / max(p_pos, 1e-6)))
    if pw < 20:
        P("[warn] pos_weight 只有 %.1f，正位占比 %.2f%%，很可能重演「全押负」的常数解" % (pw, 100 * p_pos))

    _, m_bb, model = build_all(C)
    P("[model] 参数量 {:,} ({:.3f}M)  线程 %d".format(model.count_params(), model.count_params() / 1e6) % args.threads)
    opt = tf.keras.optimizers.Adam(args.lr)

    start_ep = 0
    if args.resume:
        cks = sorted([f for f in os.listdir(args.out)
                      if f.startswith("cls_epoch_") and f.endswith(".weights.h5")],
                     key=lambda s: int(s.split("_")[2].split(".")[0]))
        if cks:
            p = os.path.join(args.out, cks[-1])
            model.load_weights(p)
            start_ep = int(cks[-1].split("_")[2].split(".")[0])
            P("[resume] 从 %s 续跑，已完成 %d 轮" % (p, start_ep))

    ho = min(args.holdout, N // 10)
    ho_idx = np.arange(N - ho, N)
    P("[holdout] %d 条（含空课 %d 条）" % (len(ho_idx), int((nchar[ho_idx] == 0).sum())))

    def eval_holdout():
        Xh = (X[ho_idx].astype(np.float32) / 255.0)[..., None]
        lg = model.predict(Xh, batch_size=32, verbose=0)
        pr = (lg > 0.0)                       # sigmoid(x)>0.5 等价于 logits>0
        gt = YM[ho_idx] > 0.5
        exact = int((pr == gt).all(axis=1).sum())
        tp = int((pr & gt).sum())
        fp = int((pr & ~gt).sum())
        fn = int((~pr & gt).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        emp = gt.sum(axis=1) == 0
        emp_ok = int((pr[emp].sum(axis=1) == 0).sum()) if emp.any() else 0
        return (exact, len(ho_idx), prec, rec, f1, emp_ok, int(emp.sum()),
                tp, int(pr.sum()), int(gt.sum()))

    def batch_iter(bs, seed, pool):
        rs = np.random.default_rng(seed)
        idx = pool[rs.permutation(len(pool))]
        for i in range(0, len(idx) - bs + 1, bs):
            b = idx[i:i + bs]
            xb = (X[b].astype(np.float32) / 255.0)[..., None]
            yield xb, YM[b]

    pool = np.array([i for i in range(N) if i not in set(ho_idx.tolist())])
    total_ep = start_ep + args.epochs
    stop_step = args.steps
    step_done = 0
    t_all = time.time()

    for ep in range(start_ep, int(np.ceil(total_ep))):
        lr_ep = args.lr * (0.7 ** max(0, ep))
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
        for xb, yb in batch_iter(args.batch, seed=2000 + ep, pool=pool):
            with tf.GradientTape() as tape:
                lg = model(xb, training=True)
                loss = tf.nn.weighted_cross_entropy_with_logits(
                    labels=yb, logits=lg, pos_weight=pw)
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
                P("  ep%d step %d/%d  %5.1f%%  loss %.4f  lr %.1e  %.2fs/step  内存 %.0fMB  已用 %.1fm  剩 %.1fm  [池 %d 条]" % (
                    ep + 1, nb, n_batch, 100.0 * nb / n_batch, run / nb, lr_ep, sps,
                    mem_mb(), el / 60.0, sps * left / 60.0, len(pool)))
            if stop_step and step_done >= stop_step:
                P("[stop] 达到 --steps %d，本轮强制存盘" % stop_step)
                model.save_weights(os.path.join(args.out, "cls_epoch_%d_partial.weights.h5" % (ep + 1)))
                P("[done] 用时 %.1f 分钟" % ((time.time() - t_all) / 60))
                return
        model.save_weights(os.path.join(args.out, "cls_epoch_%d.weights.h5" % (ep + 1)))
        exact, tot, prec, rec, f1, emp_ok, emp_n, tp, n_pred, n_gt = eval_holdout()
        # 全零预测会白送「空课 20/20」，所以那个指标只当参考；真判据是 F1 与 tp
        degenerate = (tp == 0)
        # ---- 3. 收尾自动化：每轮成绩落账，顺带清掉 --steps 残件 ----
        with open(os.path.join(args.out, "verify.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": ep + 1, "loss": round(run / max(nb, 1), 4),
                                "exact": exact, "tot": tot, "prec": round(prec, 4),
                                "rec": round(rec, 4), "f1": round(f1, 4),
                                "tp": tp, "n_pred": n_pred, "n_gt": n_gt,
                                "empty_ok": emp_ok, "empty_n": emp_n,
                                "pos_weight": round(pw, 1),
                                "degenerate": bool(degenerate),
                                "sps": round((time.time() - t0) / max(nb, 1), 3)},
                               ensure_ascii=False) + "\n")
        for f in os.listdir(args.out):
            if f.endswith("_partial.weights.h5"):
                try:
                    os.remove(os.path.join(args.out, f))
                except OSError:
                    pass
        P("[epoch %d] loss %.4f  ★字集合全对 %d/%d = %.1f%%  P %.3f R %.3f F1 %.3f" % (
            ep + 1, run / max(nb, 1), exact, tot, 100.0 * exact / tot, prec, rec, f1))
        P("          预测正位 %d / 真值正位 %d / 命中 %d；空课 %d/%d（全零预测也满分，仅参考）；"
          "内存 %.0fMB  用时 %.1f 分钟" % (
              n_pred, n_gt, tp, emp_ok, emp_n, mem_mb(), (time.time() - t0) / 60))
        if not degenerate and n_pred > 3 * max(n_gt, 1):
            P("[warn] 预测正位 %d 是真值 %d 的 %.1f 倍，偏向「多点亮」；轮数不足或 pos_weight 偏大，"
              "看下一轮是否回落" % (n_pred, n_gt, n_pred / max(n_gt, 1)))
        if degenerate:
            if n_pred == 0:
                why = "一个正位都没预测（全押负的常数解）"
            else:
                why = "预测了 %d 个正位但一个都没命中真值（常数偏置解）" % n_pred
            P("[退化] %s。最后一轮权重改名 cls_epoch_%d_degenerate.weights.h5，不覆盖 backbone" % (why, ep + 1))
            try:
                os.replace(os.path.join(args.out, "cls_epoch_%d.weights.h5" % (ep + 1)),
                           os.path.join(args.out, "cls_epoch_%d_degenerate.weights.h5" % (ep + 1)))
            except OSError:
                pass
            P("[中止] 退化解不会靠多跑几轮自己变好，停止训练。先看 pos_weight（当前 %.1f，理论应 ≈%.0f），"
              "再考虑把 lr 降到 5e-4 重来" % (pw, (1 - p_pos) / max(p_pos, 1e-6)))
            sys.exit(2)
        # 只有这轮不退化才把主干交出去（退化权重绝不能拿去 --init）
        m_bb.save_weights(os.path.join(args.out, "backbone.weights.h5"))

    P("[done] 总用时 %.1f 分钟  末内存 %.0fMB" % ((time.time() - t_all) / 60, mem_mb()))
    P("[next] 主干已存 %s，接着跑 CTC 微调：python3 train.py --init cls/backbone.weights.h5 --lr 5e-4 --epochs 5" % (
        os.path.join(args.out, "backbone.weights.h5")))


if __name__ == "__main__":
    main()
