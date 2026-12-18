# -*- coding: utf-8 -*-
"""学生模型打分 —— 口径已对齐对方裁判包 judge.py v4（2026-12-19）

三条改动（原版的问题是"算子"和"分母"都跟对方不一样，数字没法互认）：

  1) 判对口径：文本先 _norm() 去空白（半角/全角空格、零宽、BOM），再**严格整串相等**。
     与 judge.py 的 _clean() 一致，不再有"看着对但多一个空格"的假错。
  2) 双分母：同时报「全格」和「非空」。空课在全格口径里是白送分
     ——全输出空串也能拿 15.6%（= 128 条里的 20 条空课），只有非空才是真判据。
  3) 置信度三档 0.90 / 0.60，与 App 侧、与 judge.py 的 --high/--low 默认值一致。

三个模式：
  A. 合成 holdout：python3 eval_ckpt.py --ckpt ckpt/epoch_3.weights.h5 [--n 1000]
  B. 真实 35 格  ：python3 eval_ckpt.py --ckpt ... --cells35 /path/cells35_v2 --out-csv student.csv
                  产出的 CSV 列是 file,text,score,chars(+key)，与对方 judge_labels 同构，可直接对账
  C. 双模型仲裁  ：python3 eval_ckpt.py --review student.csv --judge judge_labels.csv --out-csv review.csv
                  六条规则照抄 judge.py cmd_review()，红/黄/绿三色与列名一致

--ckpt 可省略（随机初始化），用于只验通路、不评精度。
"""
import argparse
import csv
import io
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

T, H_IN, W_IN = 80, 32, 320
# 图损格：cells35_v2/truth_notes.md 写明该格扫描件本身缺字（印的是「南地方文化常」），
# 任何模型读成「南地方文化常」都是正确行为，不能判错，也不进 34 格的严格分母。
DAMAGED = {"r4_c1": "南地方文化常"}


# ---------------------------------------------------------------- 文本口径
def _norm(s):
    """去空白后再比：半角空格、全角空格 U+3000、制表、零宽、BOM 全清掉。"""
    if not s:
        return ""
    bad = {" ", "\u3000", "\t", "\u200b", "\u200c", "\u200d", "\ufeff", "\r", "\n"}
    return "".join(ch for ch in str(s) if ch not in bad).strip()


def greedy(logits, chars):
    """logits [T,C] -> (text, conf)。CTC 贪心：逐帧 argmax → 去重 → 去 blank(0)。
    conf = 各字符概率的几何平均（与 App 的整串置信度定义一致）。"""
    lg = np.asarray(logits, np.float32)
    mx = lg.max(axis=1, keepdims=True)
    e = np.exp(lg - mx)
    prob = e / e.sum(axis=1, keepdims=True)
    idx = lg.argmax(axis=1)
    out, ps, prev = [], [], -1
    for t, k in enumerate(idx):
        if k != prev and k != 0:
            out.append(chars[k] if k < len(chars) else "?")
            ps.append(float(prob[t, k]))
        prev = k
    if not out:
        return "", 1.0
    return "".join(out), float(np.exp(np.mean(np.log(np.clip(ps, 1e-6, 1.0)))))


def edit(a, b):
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[lb]


def load_charset(p):
    with io.open(p, encoding="utf-8-sig") as f:
        return [ln.rstrip("\n") for ln in f if ln.strip() != ""]


# ---------------------------------------------------------------- 前处理
def to_input(img_l):
    """等价 App 前处理：等比缩到高 32（不拉伸）→ 左对齐补白到 320 → /255。
    白=1 黑=0，不反色。"""
    a = np.asarray(img_l, np.uint8)
    h, w = a.shape[:2]
    nw = max(1, int(round(w * H_IN / float(h))))
    im = Image.fromarray(a).resize((nw, H_IN), Image.BILINEAR)
    arr = np.asarray(im, np.float32) / 255.0
    out = np.ones((H_IN, W_IN), np.float32)
    out[:, :min(nw, W_IN)] = arr[:, :min(nw, W_IN)]
    return out


def gray_of(path):
    """(299R+587G+114B)/1000，与 Java / ONNX 侧同一套系数。"""
    im = Image.open(path).convert("RGB")
    a = np.asarray(im, np.float32)
    return np.round((299.0 * a[..., 0] + 587.0 * a[..., 1] + 114.0 * a[..., 2]) / 1000.0).astype(np.uint8)


# ---------------------------------------------------------------- 模型
def load_model(ckpt, charset):
    from model_def import build_all
    chars = load_charset(charset)
    m_ctc, _, _ = build_all(len(chars))
    if ckpt:
        m_ctc.load_weights(ckpt)
        print("[ckpt] %s  参数量 %d" % (ckpt, m_ctc.count_params()))
    else:
        print("[warn] 未给 --ckpt，用随机初始化，只验通路，数字无意义")
    return m_ctc, chars


# ---------------------------------------------------------------- 模式 B：真实 35 格
def run_cells35(m, chars, d, out_csv, hi, lo):
    truth = {}
    with io.open(os.path.join(d, "truth.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            key = "r%s_c%s" % (r["row"].strip(), r["col"].strip())
            truth[key] = _norm(r.get("text", ""))
    files = [p for p in sorted(os.listdir(d))
             if p.lower().endswith(".png") and os.path.splitext(p)[0] in truth]
    print("[cells35] %d 张真图，truth.csv %d 行" % (len(files), len(truth)))

    arrs = [to_input(gray_of(os.path.join(d, f))) for f in files]
    preds = m.predict(np.stack(arrs, 0)[..., None], verbose=0)

    rows, confs = [], []
    ok = tot = ok_ne = tot_ne = dmg_hit = dmg_tot = 0
    for f, lg in zip(files, preds):
        k = os.path.splitext(f)[0]
        pred, conf = greedy(lg, chars)
        tr = truth[k]
        rows.append({"file": f, "text": pred, "score": round(conf, 4),
                     "chars": len(_norm(pred)), "key": k})
        confs.append(conf)
        if k in DAMAGED:
            dmg_tot += 1
            dmg_hit += int(_norm(pred) == _norm(DAMAGED[k]))
            continue
        tot += 1
        hit = int(_norm(pred) == tr)
        ok += hit
        if tr:
            tot_ne += 1
            ok_ne += hit

    confs = np.array(confs) if confs else np.array([0.0])
    n = max(len(files), 1)
    g = int((confs >= hi).sum())
    y = int(((confs >= lo) & (confs < hi)).sum())
    r = int((confs < lo).sum())
    print("-" * 62)
    print("全格严格命中 : %d/%d = %.2f%%   （图损 %d 格单列，不进分母）" % (
        ok, tot, 100.0 * ok / max(tot, 1), dmg_tot))
    print("非空严格命中 : %d/%d = %.2f%%" % (ok_ne, tot_ne, 100.0 * ok_ne / max(tot_ne, 1)))
    if dmg_tot:
        got = next((x["text"] for x in rows if x["key"] in DAMAGED), "")
        print("图损格 %s : 读出 %r → 按 alt 真值 %r 算 %s" % (
            list(DAMAGED)[0], got, list(DAMAGED.values())[0], "对" if dmg_hit else "错"))
    print("三档分布     : 绿≥%.2f %d (%.1f%%)  黄 %.2f~%.2f %d (%.1f%%)  红<%.2f %d (%.1f%%)" % (
        hi, g, 100.0 * g / n, lo, hi, y, 100.0 * y / n, lo, r, 100.0 * r / n))
    print("-" * 62)
    for x in rows:
        tr = truth.get(x["key"], "")
        flag = "图损" if x["key"] in DAMAGED else ("OK  " if _norm(x["text"]) == tr else "错  ")
        print("  %s %-8s 真值 %-12r 预测 %-12r conf %.3f" % (flag, x["key"], tr, x["text"], x["score"]))
    if out_csv:
        write_csv(rows, out_csv, ["file", "text", "score", "chars", "key"])
        print("[out] 学生侧标签已写 %s（可喂 judge.py audit 或本脚本 --review）" % out_csv)
    return {"ok": ok, "tot": tot, "ok_ne": ok_ne, "tot_ne": tot_ne}


# ---------------------------------------------------------------- 模式 A：合成 holdout
def run_holdout(m, chars, data, n, hi, lo):
    d = np.load(data)
    x, texts = d["x"], [str(t) for t in d["texts"]]
    N = len(x)
    if n:
        rng = np.random.default_rng(7)
        sel = np.sort(rng.choice(N, min(n, N), replace=False))
    else:
        sel = np.arange(max(0, N - 128), N)     # 与训练脚本一致的固定末 128 条
    print("[holdout] %d 条（%s 末段，含空课 %d 条）" % (
        len(sel), os.path.basename(data), sum(1 for i in sel if not _norm(texts[i]))))

    exact = ok_ne = tot_ne = char_ok = char_tot = 0
    confs, samples, per_char_err = [], [], {}
    for s in range(0, len(sel), 32):
        idxs = sel[s:s + 32]
        preds = m.predict(x[idxs].astype(np.float32)[..., None] / 255.0, verbose=0)
        for k, i in enumerate(idxs):
            tr = _norm(texts[i])
            pred, conf = greedy(preds[k], chars)
            predn = _norm(pred)
            confs.append(conf)
            exact += int(predn == tr)
            if tr:
                tot_ne += 1
                ok_ne += int(predn == tr)
            e = edit(predn, tr)
            char_tot += max(len(tr), 1)
            char_ok += max(len(tr), 1) - min(e, len(tr))
            if len(samples) < 12:
                samples.append((tr, predn, conf))
            for a, b in zip(predn.ljust(len(tr)), tr):
                if a != b:
                    per_char_err[b] = per_char_err.get(b, 0) + 1

    nsel = max(len(sel), 1)
    confs = np.array(confs) if confs else np.array([0.0])
    g = int((confs >= hi).sum())
    y = int(((confs >= lo) & (confs < hi)).sum())
    r = int((confs < lo).sum())
    print("-" * 62)
    print("全格严格命中 : %d/%d = %.2f%%   ← 空课白送分，别只看这个" % (exact, len(sel), 100.0 * exact / nsel))
    print("非空严格命中 : %d/%d = %.2f%%   ← 真判据" % (ok_ne, tot_ne, 100.0 * ok_ne / max(tot_ne, 1)))
    print("字符正确率   : %.2f%%  (CER %.2f%%)" % (100.0 * char_ok / max(char_tot, 1),
                                              100.0 * (1 - char_ok / max(char_tot, 1))))
    print("三档分布     : 绿≥%.2f %d (%.1f%%)  黄 %.2f~%.2f %d (%.1f%%)  红<%.2f %d (%.1f%%)" % (
        hi, g, 100.0 * g / nsel, lo, hi, y, 100.0 * y / nsel, lo, r, 100.0 * r / nsel))
    print("-" * 62)
    for tr, pred, conf in samples:
        print(" 真值 %-14r 预测 %-14r conf %.3f" % (tr, pred, conf))
    top = sorted(per_char_err.items(), key=lambda kv: -kv[1])[:10]
    if top:
        print("错得最多的字: " + "  ".join("%s×%d" % (k or "<空>", v) for k, v in top))


# ---------------------------------------------------------------- 模式 C：双模型仲裁
def _read_csv(path):
    with io.open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _key_of(r):
    k = (r.get("key") or "").strip()
    if k:
        return k
    return os.path.splitext(os.path.basename((r.get("file") or "").strip()))[0]


def _text_score(r):
    try:
        s = float(r.get("score") or 0.0)
    except (TypeError, ValueError):
        s = 0.0
    return _norm(r.get("text", "")), s


def run_review(primary_csv, judge_csv, out_csv, hi, lo):
    """六条仲裁规则，语义与 judge.py cmd_review() 一致：
       一致且双方都 ≥hi → 绿；一致但有一方 <lo → 红；其余一致 → 黄
       都空 → 绿；空/非空冲突 → 红
       文本不一致且双方都 ≥hi → 红（都自信却不同，必有一个错）；否则黄
       我方额外加一条：图损格 → 灰（不可判，不进统计）
    """
    prim = {_key_of(r): r for r in _read_csv(primary_csv)}
    lab = {_key_of(r): r for r in _read_csv(judge_csv)}
    rows = []
    stat = {"green": 0, "yellow": 0, "red": 0, "gray": 0}
    for k in sorted(set(prim) | set(lab), key=str):
        pt, ps = _text_score(prim[k]) if k in prim else ("", 0.0)
        jt, js = _text_score(lab[k]) if k in lab else ("", 0.0)
        if k in DAMAGED:
            color, reason = "gray", "图损格，不可判"
        elif pt and jt and pt == jt:
            color = "green" if min(ps, js) >= hi else ("yellow" if min(ps, js) >= lo else "red")
            reason = "一致"
        elif not pt and not jt:
            color, reason = "green", "一致(都空)"
        elif (not pt) != (not jt):
            color, reason = "red", "空/非空冲突"
        else:
            color = "red" if (ps >= hi and js >= hi) else "yellow"
            reason = "文本不一致"
        stat[color] += 1
        if k not in prim:
            reason += "丨学生侧缺这一格"
        if k not in lab:
            reason += "丨裁判侧缺这一格"
        rows.append({"key": k, "primary": pt, "primary_score": round(ps, 4),
                     "judge": jt, "judge_score": round(js, 4),
                     "verdict": color, "reason": reason})
    print("仲裁：绿 %d / 黄 %d / 红 %d / 灰 %d（共 %d）" % (
        stat["green"], stat["yellow"], stat["red"], stat["gray"], len(rows)))
    need = [x for x in rows if x["verdict"] not in ("green", "gray")]
    print("需要人工看的：%d 格" % len(need))
    for x in need[:20]:
        print("  [%s] %-8s 学生=%r(%.2f) 裁判=%r(%.2f) %s" % (
            x["verdict"], x["key"], x["primary"], x["primary_score"],
            x["judge"], x["judge_score"], x["reason"]))
    if out_csv:
        write_csv(rows, out_csv, ["key", "primary", "primary_score", "judge", "judge_score",
                                 "verdict", "reason"])
        print("[out] 仲裁表已写 %s" % out_csv)
    return stat


def write_csv(rows, path, cols):
    if not path:
        return
    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)
    with io.open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="不填=随机初始化，只验通路")
    ap.add_argument("--charset", default=os.path.join(HERE, "charset.txt"))
    ap.add_argument("--data", default=os.path.join(HERE, "s2", "data_12k.npz"))
    ap.add_argument("--n", type=int, default=0, help="holdout 抽样条数；0=固定末 128 条")
    ap.add_argument("--cells35", default="", help="真实 35 格目录（含 truth.csv 与 r*_c*.png）")
    ap.add_argument("--out-csv", default="", help="学生侧 / 仲裁结果的输出 CSV")
    ap.add_argument("--review", default="", help="学生侧 CSV，与 --judge 做仲裁")
    ap.add_argument("--judge", default="", help="裁判侧 CSV（judge_labels_*.csv）")
    ap.add_argument("--high", type=float, default=0.90)
    ap.add_argument("--low", type=float, default=0.60)
    args = ap.parse_args()

    if args.review:
        if not args.judge:
            ap.error("--review 需要同时给 --judge")
        run_review(args.review, args.judge, args.out_csv, args.high, args.low)
        return

    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    m, chars = load_model(args.ckpt, args.charset)
    if args.cells35:
        run_cells35(m, chars, args.cells35, args.out_csv, args.high, args.low)
    else:
        run_holdout(m, chars, args.data, args.n, args.high, args.low)


if __name__ == "__main__":
    main()
