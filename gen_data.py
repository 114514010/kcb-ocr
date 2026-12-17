#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KCB-OCR 合成数据生成器（S2）
- 渲染：6 套中文字体，字高/行位/边距按 48 个真实格的实测先验抽样
- 退化：光照不均、模糊、噪声、对比度、断笔、轻微旋转（模拟手机拍/扫描）
- 前处理：严格复刻 App（等价高 32、等比、左对齐补白到 320、/255，白=1 黑=0）

用法
  python3 gen_data.py peek  500            # 出 500 张目检拼图
  python3 gen_data.py build 12000          # 出 12000 条训练集 npz

产物
  s2/synth_peek_500.png    目检拼图
  s2/data_12k.npz          x uint8[N,32,320] / y int32 变长拼接 / ylen int32 / texts
"""
import io
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))


def _first_exist(*ps):
    for p in ps:
        if os.path.exists(p):
            return p
    return ps[0]


CHARSET = _first_exist(os.path.join(HERE, "charset.txt"),
                       os.path.join(os.path.dirname(HERE), "charset", "charset.txt"))
WORDS = _first_exist(os.path.join(HERE, "科目词表_v1.csv"),
                     os.path.join(os.path.dirname(HERE), "charset", "科目词表_v1.csv"))
OUT = os.path.join(HERE, "s2")

CELL_H, CELL_W = 128, 400        # 真实格尺寸（实测 48 格全是 128×400）
IN_H, IN_W = 32, 320             # 模型输入

FONTS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
    "/usr/share/fonts/truetype/arphic/ukai.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]
# 分组权重：真实课表原词权重最高，越"通用"越少见
GROUP_W = {"P0": 8, "P1": 5, "P2": 3, "P3": 2, "P4": 2, "P5": 1}
EMPTY_RATE = 0.20                # 空格样本占比（规格书要求 20%）

rng = np.random.default_rng(20261216)
_font_cache = {}


def load_charset():
    with open(CHARSET, encoding="utf-8-sig") as f:
        lines = [l.rstrip("\n") for l in f if l.strip() != ""]
    assert lines[0] == "<blank>", "第 0 行必须是 <blank>"
    return lines


def load_words():
    """容错读词表：去 BOM、去空行、去行首行尾空白。Excel 另存的 csv 也能吃。"""
    import csv
    with open(WORDS, encoding="utf-8-sig") as f:
        txt = "\n".join(l for l in f.read().splitlines() if l.strip())
    rows = list(csv.DictReader(io.StringIO(txt)))
    words, weights = [], []
    for r in rows:
        w = (r.get("词") or "").strip()
        g = (r.get("分组") or "").strip()
        if not w:
            continue
        gw = 1
        for k, v in GROUP_W.items():
            if g.startswith(k):
                gw = v
        words.append(w)
        weights.append(gw)
    p = np.array(weights, dtype=np.float64)
    return words, p / p.sum()


def get_font(path, size):
    key = (path, size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(path, size, index=0)
    return _font_cache[key]


def render_line(text, font_path):
    """把一行字渲染成 128×400 的灰度格图，字高/边距按实测先验抽样。"""
    f = get_font(font_path, 200)
    canvas = Image.new("L", (6000, 700), 255)
    ImageDraw.Draw(canvas).text((100, 100), text, font=f, fill=0)
    a = np.asarray(canvas)
    ys, xs = np.where(a < 200)
    if len(xs) == 0:
        return np.full((CELL_H, CELL_W), 255, np.uint8)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    glyph = canvas.crop((x0, y0, x1 + 1, y1 + 1))
    gw, gh = glyph.size

    # 字高：实测中位 0.746，抽样 0.66~0.84
    ratio = float(np.clip(rng.normal(0.746, 0.035), 0.66, 0.84))
    th = max(8, int(round(ratio * CELL_H)))
    scale = th / gh
    tw = max(1, int(round(gw * scale)))
    if tw > CELL_W - 2:                      # 超宽就等比缩到贴边
        scale *= (CELL_W - 2) / tw
        th = max(8, int(round(gh * scale)))
        tw = CELL_W - 2
    glyph = glyph.resize((tw, th), Image.LANCZOS)

    cell = Image.new("L", (CELL_W, CELL_H), 255)
    # 左边距：实测中位 0，抽样 0~0.12；纵向居中 + 抖动
    x = int(round(np.clip(rng.normal(0.02, 0.03), 0, 0.12) * CELL_W))
    x = min(x, max(0, CELL_W - tw))
    y = int(round((CELL_H - th) / 2 + rng.normal(0, 0.03) * CELL_H))
    y = int(np.clip(y, 0, CELL_H - th))
    cell.paste(glyph, (x, y))
    return np.asarray(cell, np.uint8)


def degrade(img, level=None):
    """模拟拍照/扫描退化。level: 0 清晰扫描 ~ 1 手机拍。"""
    if level is None:
        level = float(rng.beta(2.0, 5.0))     # 偏清晰
    a = img.astype(np.float32)

    # 1) 光照不均（低频）
    if rng.random() < 0.75:
        yy, xx = np.mgrid[0:CELL_H, 0:CELL_W]
        gx = rng.uniform(-1, 1) * 0.18
        gy = rng.uniform(-1, 1) * 0.10
        grad = 1.0 + gx * (xx / CELL_W - 0.5) * 2 + gy * (yy / CELL_H - 0.5) * 2
        a = a * grad

    # 2) 对比度/亮度
    a = a * rng.uniform(0.92, 1.05) + rng.uniform(-12, 8)

    # 3) 模糊（先模糊再降采样，等价真机的光学模糊）
    if rng.random() < 0.85:
        r = rng.uniform(0.3, 0.8 + 1.4 * level)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r))
        a = np.asarray(im, np.float32)

    # 4) 断笔 / 笔画变细（模拟墨淡、扫描阈值）
    if rng.random() < 0.18:
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        im = im.filter(ImageFilter.MaxFilter(3)) if rng.random() < 0.35 else im.filter(ImageFilter.MinFilter(3))
        a = np.asarray(im, np.float32)

    # 5) 噪声
    if rng.random() < 0.8:
        a = a + rng.normal(0, rng.uniform(3, 6 + 10 * level), a.shape)
    if rng.random() < 0.25:                   # 椒盐
        m = rng.random(a.shape) < rng.uniform(0.0005, 0.003)
        a[m] = rng.choice([0.0, 255.0], size=int(m.sum()))

    # 6) 轻微旋转（±1.2°，白底填充）
    if rng.random() < 0.5:
        ang = rng.uniform(-1.2, 1.2)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).rotate(
            ang, resample=Image.BILINEAR, fillcolor=255)
        a = np.asarray(im, np.float32)

    return np.clip(a, 0, 255).astype(np.uint8)


def to_input(img, jitter_w=True):
    """严格复刻 App 前处理：等比缩到高 32 → 左对齐补白到 320 → /255（白=1 黑=0）。"""
    h, w = img.shape
    nw = max(1, int(round(w * IN_H / h)))
    im = Image.fromarray(img).resize((nw, IN_H), Image.BILINEAR)
    arr = np.asarray(im, np.float32) / 255.0
    out = np.ones((IN_H, IN_W), np.float32)        # 白底 1.0
    if jitter_w and nw < IN_W:
        off = 0
        out[:, off:off + nw] = arr[:, :nw]
    else:
        out[:, :min(nw, IN_W)] = arr[:, :min(nw, IN_W)]
    return out


def calibrate_ink(cell, x, target):
    """把墨迹密度校准到真实分布（实测中位 0.057）：淡了就加粗，重了就削细。"""
    for _ in range(2):
        d = float((x < 0.5).mean())
        if d < target * 0.85:
            cell = np.asarray(Image.fromarray(cell).filter(ImageFilter.MinFilter(3)))
            x = to_input(cell)
        elif d > target * 1.30:
            cell = np.asarray(Image.fromarray(cell).filter(ImageFilter.MaxFilter(3)))
            x = to_input(cell)
        else:
            break
    return x


def make_one(words, wprob, char2idx):
    if rng.random() < EMPTY_RATE:
        text = ""
    else:
        # 5% 概率拼两个词（模拟"数学/物理"这种一格双科）
        if rng.random() < 0.05 and len(words) > 1:
            i, j = rng.choice(len(words), 2, replace=False, p=wprob)
            text = words[i] + ("" if rng.random() < 0.5 else " ")
            text = text.strip()
        else:
            text = words[rng.choice(len(words), p=wprob)]
    font_path = FONTS[int(rng.integers(len(FONTS)))]
    cell = render_line(text, font_path) if text else np.full((CELL_H, CELL_W), 255, np.uint8)
    cell = degrade(cell)
    x = to_input(cell)
    if text:
        target = float(np.clip(rng.normal(0.057, 0.022), 0.020, 0.130))
        x = calibrate_ink(cell, x, target)
    if not text:
        y = np.zeros(0, np.int32)
    else:
        y = np.array([char2idx[c] for c in text if c in char2idx], np.int32)
        if len(y) == 0:
            x = np.ones((IN_H, IN_W), np.float32)
    return x, y


def montage(samples, cols=25, tag=""):
    n = len(samples)
    rows = (n + cols - 1) // cols
    th, tw = IN_H, IN_W
    gap = 4
    W = cols * (tw + gap) + gap
    H = rows * (th + gap + 12) + gap
    canvas = Image.new("L", (W, H), 210)
    d = ImageDraw.Draw(canvas)
    small = ImageFont.truetype(FONTS[0], 10)
    for i, (x, y, t) in enumerate(samples):
        r, c = divmod(i, cols)
        X = gap + c * (tw + gap)
        Y = gap + r * (th + gap + 12)
        im = Image.fromarray((x * 255).astype(np.uint8)).convert("L")
        canvas.paste(im, (X, Y))
        d.text((X, Y + th + 1), (t or "·")[:26], font=small, fill=0)
    canvas.save(os.path.join(OUT, "synth_peek%s.png" % tag))
    return canvas.size


def main():
    os.makedirs(OUT, exist_ok=True)
    lines = load_charset()
    char2idx = {c: i for i, c in enumerate(lines) if c != "<blank>"}
    words, wprob = load_words()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "peek"

    if cmd == "peek":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 500
        samples = []
        for _ in range(n):
            x, y = make_one(words, wprob, char2idx)
            t = "".join(lines[i] for i in y)
            samples.append((x, y, t))
        size = montage(samples[:500], cols=25, tag="_500")
        lens = [len(s[1]) for s in samples]
        empt = sum(1 for s in samples if len(s[1]) == 0)
        print("生成 %d 张，拼图 %s" % (n, size))
        print("字数分布: 空 %d / 2字 %d / 3-4字 %d / 5字以上 %d" % (
            empt, sum(1 for l in lens if l == 2),
            sum(1 for l in lens if 3 <= l <= 4), sum(1 for l in lens if l >= 5)))
        uniq = len({s[2] for s in samples if s[2]})
        print("不同文本 %d 种" % uniq)

    elif cmd == "build":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
        X = np.zeros((n, IN_H, IN_W), np.uint8)
        ys, ylens, texts = [], [], []
        import time as _t
        _t0 = _t.time()
        for i in range(n):
            x, y = make_one(words, wprob, char2idx)
            X[i] = (x * 255).astype(np.uint8)
            ys.append(y)
            ylens.append(len(y))
            texts.append("".join(lines[j] for j in y))
            if (i + 1) % 500 == 0:
                el = _t.time() - _t0
                sps = el / (i + 1)
                print("  生成 %d/%d  %5.1f%%  %.0f 张/秒  已用 %.1fs  剩 %.0fs" % (
                    i + 1, n, 100.0 * (i + 1) / n, 1.0 / max(sps, 1e-9), el, sps * (n - i - 1)),
                    flush=True)
        yflat = np.concatenate(ys) if ys else np.zeros(0, np.int32)
        np.savez_compressed(os.path.join(OUT, "data_%dk.npz" % (n // 1000)),
                            x=X, y=yflat, ylen=np.array(ylens, np.int32),
                            texts=np.array(texts))
        print("写出 data_%dk.npz  x=%s 标签总数=%d" % (n // 1000, X.shape, len(yflat)))

    else:
        print(__doc__)


if __name__ == "__main__":
    main()
