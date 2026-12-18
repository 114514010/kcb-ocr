# -*- coding: utf-8 -*-
"""阶段一分类器的「判定阈值扫描」——不重训，只把点亮门槛从 0 挪到最优处。

为什么需要：
  现在的判据是 `sigmoid(logit) > 0.5`，等价 `logit > 0`。可 pos_weight≈123 的加权训练
  会把 logits 整体推高，于是每格点亮五六十个位置（真值只有 2.9 个）：Recall 0.59 但
  Precision 0.03。模型其实"看见"了字，只是门槛设错了位置。
  这件工具在 holdout 上把所有可能的门槛都试一遍，给出 F1 最高的那一个。

用法：
  python3 tune_thresh.py --ckpt cls/cls_epoch_2.weights.h5
  python3 tune_thresh.py --ckpt cls/cls_epoch_2.weights.h5 --lo -2 --hi 10 --step 0.25
  python3 tune_thresh.py --ckpt ... --npz /tmp/tiny.npz --holdout 32

产物：
  屏幕上的「τ / 正位数 / P / R / F1 / 字集合全对」表 + 最佳点
  --out-json（默认 cls/thresh.json）记录最佳 τ 及该点的全部指标，供下游直接读
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def norm(s):
    bad = {" ", "\u3000", "\t", "\u200b", "\ufeff", "\r", "\n"}
    return "".join(ch for ch in str(s or "") if ch not in bad).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="cls_epoch_N.weights.h5（多标签分类模型）")
    ap.add_argument("--npz", default=os.path.join(HERE, "s2", "data_12k.npz"))
    ap.add_argument("--charset", default=os.path.join(HERE, "charset.txt"))
    ap.add_argument("--holdout", type=int, default=128, help="用末 N 条当验证集，与训练脚本一致")
    ap.add_argument("--lo", type=float, default=-3.0)
    ap.add_argument("--hi", type=float, default=8.0)
    ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from model_def import build_all

    with open(args.charset, encoding="utf-8") as f:
        chars = [l.rstrip("\n") for l in f]
    C = len(chars)

    d = np.load(args.npz, allow_pickle=True)
    X = d["x"]
    texts = [str(t) for t in d["texts"]]
    N = X.shape[0]
    ho = min(args.holdout, N // 10)
    idx = np.arange(N - ho, N)

    # 多标签真值：这一格出现过哪些字（与 cls_train 完全同一套构造）
    ch2i = {ch: i for i, ch in enumerate(chars)}
    GT = np.zeros((len(idx), C), np.bool_)
    for r, i in enumerate(idx):
        for ch in texts[i]:
            j = ch2i.get(ch)
            if j is not None:
                GT[r, j] = True
    gt_sum = int(GT.sum())

    _, _, m = build_all(C)
    m.load_weights(args.ckpt)
    lg = m.predict(X[idx].astype(np.float32)[..., None] / 255.0, batch_size=32, verbose=0)
    print("[ckpt] %s  验证 %d 格  真值正位 %d（每格 %.2f 个字）" % (
        os.path.basename(args.ckpt), len(idx), gt_sum, gt_sum / max(len(idx), 1)))

    def score(tau):
        pr = lg > tau
        tp = int((pr & GT).sum())
        fp = int((pr & ~GT).sum())
        fn = int((~pr & GT).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        exact = int((pr == GT).all(axis=1).sum())
        emp = GT.sum(axis=1) == 0
        emp_ok = int((pr[emp].sum(axis=1) == 0).sum()) if emp.any() else 0
        return dict(tau=round(float(tau), 3), tp=tp, n_pred=int(pr.sum()), prec=prec, rec=rec,
                    f1=f1, exact=exact, tot=len(idx), emp_ok=emp_ok, emp_n=int(emp.sum()))

    taus = np.arange(args.lo, args.hi + 1e-9, args.step)
    rows = [score(t) for t in taus]
    base = score(0.0)
    best = max(rows, key=lambda r: (r["f1"], r["exact"]))

    print("-" * 86)
    print(" %6s %6s %8s %8s %6s %6s %10s" % ("τ", "正位数", "P", "R", "F1", "全对", "空课"))
    print("-" * 86)
    # 只印「正位数有明显变化」的行，避免几十行同值刷屏；当前点与最佳点必印
    tol = max(1, int(gt_sum * 0.01))
    shown, prev = [], None
    for r in rows:
        if (r["tau"] == 0.0 or r is best or prev is None
                or abs(r["n_pred"] - prev) >= tol):
            shown.append(r)
            prev = r["n_pred"]
    for r in shown:
        mark = ""
        if r["tau"] == 0.0:
            mark += " ←当前(>0)"
        if r is best:
            mark += " ★最佳"
        print(" %6.2f %6d %8.3f %8.3f %6.3f %6d %10s%s" % (
            r["tau"], r["n_pred"], r["prec"], r["rec"], r["f1"], r["exact"],
            "%d/%d" % (r["emp_ok"], r["emp_n"]), mark))
    print("-" * 86)
    print("当前阈值 τ=0   : P %.3f R %.3f F1 %.3f  字集合全对 %d/%d  正位 %d" % (
        base["prec"], base["rec"], base["f1"], base["exact"], base["tot"], base["n_pred"]))
    print("最佳阈值 τ=%.2f : P %.3f R %.3f F1 %.3f  字集合全对 %d/%d  正位 %d（真值 %d）" % (
        best["tau"], best["prec"], best["rec"], best["f1"], best["exact"], best["tot"],
        best["n_pred"], gt_sum))
    gain = (best["f1"] - base["f1"]) * 100
    print("F1 提升 %.1f 个百分点；正位数 %.1f 倍 → %.1f 倍" % (
        gain, base["n_pred"] / max(gt_sum, 1), best["n_pred"] / max(gt_sum, 1)))
    if best["prec"] < 0.5:
        print("[判读] 即使最佳阈值下 Precision 仍 < 0.5，说明主干特征不够，靠调阈值救不回来，"
              "该加轮数或降 lr 重训")
    elif best["f1"] >= 0.6:
        print("[判读] 最佳阈值下 F1 ≥ 0.6，主干可用：可以拿这份 weights 的 backbone 去 --init CTC")
    else:
        print("[判读] 特征方向上是对的，再训 2 轮通常能把 F1 推上去")

    out = args.out_json or os.path.join(HERE, "cls", "thresh.json")
    try:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"ckpt": os.path.abspath(args.ckpt), "best": best, "base_tau0": base,
                       "grid": rows}, f, ensure_ascii=False, indent=2)
        print("[out] 已写 %s" % out)
    except OSError as e:
        print("[warn] 写 %s 失败：%s" % (out, e))


if __name__ == "__main__":
    main()
