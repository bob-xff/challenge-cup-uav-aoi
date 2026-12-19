# -*- coding: utf-8 -*-
"""
review_new_points.py —— 换点后的收尾复核
==========================================
1. 把 01_逐路口双联图/ 里已被替换掉的旧图归档到 _已替换_旧图/（只移动，不删除）；
2. 把本次所有换过的点拼成一张放大复核图，供人工目视确认。

依据：data/cross_junctions.bak_换点前.json 与当前 cross_junctions.json 的 selected 差异。
"""
from __future__ import annotations

import csv
import glob
import io
import json
import os

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "路口实景图片_标准十字路口")
D_POINT = os.path.join(OUT, "01_逐路口双联图")
OLD_DIR = os.path.join(D_POINT, "_已替换_旧图")


def archive_old():
    rows = list(csv.DictReader(io.open(
        os.path.join(OUT, "路口坐标.csv"), encoding="utf-8-sig")))
    keep = {r["图片相对路径"] for r in rows}
    files = [p for p in glob.glob(os.path.join(D_POINT, "**", "*.jpg"),
                                  recursive=True) if OLD_DIR not in p]
    moved = 0
    for full in files:
        rel = os.path.relpath(full, OUT).replace("\\", "/")
        if rel not in keep:
            os.makedirs(OLD_DIR, exist_ok=True)
            os.rename(full, os.path.join(OLD_DIR, os.path.basename(full)))
            moved += 1
    print("当前有效图片 %d 张，归档旧图 %d 张" % (len(keep), moved), flush=True)
    return rows


def changed_points():
    old = json.load(io.open(os.path.join(DATA, "cross_junctions.bak_换点前.json"),
                            encoding="utf-8"))
    new = json.load(io.open(os.path.join(DATA, "cross_junctions.json"),
                            encoding="utf-8"))
    out = []
    for key in new:
        for i, (a, b) in enumerate(zip(old[key]["selected"], new[key]["selected"]), 1):
            if abs(a[0] - b[0]) > 1e-6 or abs(a[1] - b[1]) > 1e-6:
                out.append((key, i))
    return out


def main():
    rows = archive_old()
    targets = changed_points()
    print("本次换点 %d 处: %s" % (len(targets), targets), flush=True)

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
    except Exception:
        font = ImageFont.load_default()

    TW, TH, CELL, COLS = 400, 400, 444, 4
    n = len(targets)
    canvas = Image.new("RGB", (COLS * TW, ((n + COLS - 1) // COLS) * CELL), "white")
    d = ImageDraw.Draw(canvas)
    for i, (key, num) in enumerate(targets):
        r = next((x for x in rows if x["场景"] == key and x["点号"] == "P%d" % num), None)
        if r is None:
            continue
        im = Image.open(os.path.join(OUT, r["图片相对路径"])).convert("RGB")
        cx, cy = 384, 48 + 384
        crop = im.crop((cx - 190, cy - 190, cx + 190, cy + 190)).resize((TW - 6, TH - 6))
        x, y = (i % COLS) * TW + 3, (i // COLS) * CELL + 3
        canvas.paste(crop, (x, y))
        d.text((x + 4, y + TH), "%s P%d  %s" % (key, num, r["相交道路"][:22]),
               fill="black", font=font)
        d.text((x + 4, y + TH + 19), "夹角 %s  信号 %s" %
               (r["四臂夹角(度)"], r["信号控制"]), fill="#444", font=font)
    path = os.path.join(OUT, "_复核_换点后放大.png")
    canvas.save(path)
    print("->", path, canvas.size, flush=True)


if __name__ == "__main__":
    main()
