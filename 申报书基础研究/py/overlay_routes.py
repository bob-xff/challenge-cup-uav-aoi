# -*- coding: utf-8 -*-
"""
overlay_routes.py —— 把多路口对比仿真算出的巡飞路线叠到真实航拍上
=====================================================================
底图  : data/tile_cache_cross/ 里已缓存的 Esri 航拍瓦片（完全离线，不再联网）
路线  : data/multi_scene_cross.json 中 η=1.7 的 7 个 case
        seq_eq  = 等权最短环（每点一圈一次）
        seq_age = 加权最短周期路线（阈值严的点一圈访问多次）
点位  : data/scenes_cross.json 的 WGS84 坐标，颜色表示 A_max 严格程度

输出  : 路口实景图片_标准十字路口/04_实景叠加仿真路线/
        7 张逐场景叠加图 + 1 张七场景一览拼图
"""
from __future__ import annotations

import io
import json
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_intersection_photos as F  # noqa: E402

ROOT = F.ROOT
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "路口实景图片_标准十字路口")
DST = os.path.join(OUT, "04_实景叠加仿真路线")
TCACHE = os.path.join(DATA, "tile_cache_cross")
os.makedirs(DST, exist_ok=True)

SCENE_CN = {"foshan4": "佛山禅城", "shenzhen4": "深圳福田·4",
            "shenzhen6": "深圳福田·6", "hangzhou4": "杭州西湖",
            "beijing6": "北京朝阳", "nanjing5": "南京鼓楼",
            "tianjin4": "天津和平"}
AGE = (107, 76, 154)      # 紫：AGE 加权最短周期
EQ = (235, 235, 235)      # 浅灰：EQ 等权最短环
STRICT = (214, 69, 65)    # 红：阈值严
LOOSE = (58, 110, 180)    # 蓝：阈值松
HEAD, FOOT = 78, 66
ETA = 1.7
# 逐场景航拍视野覆盖：数字越大，视野越小（更贴近路口与轨迹）。
# 佛山 2×2 方格网点位集中，用 z18 把视野从 ~1400 m 收到 ~700 m；
# 其余场景点位跨度大，仍用 z17 保证全部点位在画面内。
ZOOM_OVERRIDE = {"foshan4": 18}


def font(sz):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", sz)
    except Exception:
        return ImageFont.load_default()


F_T = font(21)
F_S = font(15)
F_X = font(13)


def tile(key):
    p = os.path.join(TCACHE, "%s_%d_%d_%d.png" % key)
    if os.path.exists(p):
        try:
            return Image.open(p).convert("RGB")
        except Exception:
            pass
    return None


def zoom_tiles(latlon, zmax):
    """给定最高层级，返回该场景 5x5 底图所需的瓦片 key。"""
    lats, lons = [p[0] for p in latlon], [p[1] for p in latlon]
    z = zmax
    while z > 12:
        x0, y0 = F.deg2num(max(lats), min(lons), z)
        x1, y1 = F.deg2num(min(lats), max(lons), z)
        if max(x1 - x0, y1 - y0) <= 3.2:
            break
        z -= 1
    clat, clon = (max(lats) + min(lats)) / 2, (max(lons) + min(lons)) / 2
    x, y = F.deg2num(clat, clon, z)
    cx, cy = int(x), int(y)
    return z, {("esri", z, cx + dx, cy + dy)
               for dx in range(-2, 3) for dy in range(-2, 3)}


def basemap(latlon, zmax=17):
    """与 F.overview 同一套 z/瓦片网格，直接读本地缓存。"""
    lats, lons = [p[0] for p in latlon], [p[1] for p in latlon]
    z = zmax
    while z > 12:
        x0, y0 = F.deg2num(max(lats), min(lons), z)
        x1, y1 = F.deg2num(min(lats), max(lons), z)
        if max(x1 - x0, y1 - y0) <= 3.2:
            break
        z -= 1
    clat, clon = (max(lats) + min(lats)) / 2, (max(lons) + min(lons)) / 2
    x, y = F.deg2num(clat, clon, z)
    cx, cy, radius = int(x), int(y), 2
    span = (2 * radius + 1) * F.TILE
    canvas = Image.new("RGB", (span, span), "#E8E6E0")
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            im = tile(("esri", z, cx + dx, cy + dy))
            if im is not None:
                canvas.paste(im, ((dx + radius) * F.TILE, (dy + radius) * F.TILE))
    pix = []
    for la, lo in latlon:
        xx, yy = F.deg2num(la, lo, z)
        pix.append(((xx - (cx - radius)) * F.TILE, (yy - (cy - radius)) * F.TILE))
    return canvas, pix, z, F.m_per_px(clat, z)


def dashed(d, a, b, color, width=3, dash=13, gap=10):
    ax, ay = a
    bx, by = b
    L = math.hypot(bx - ax, by - ay)
    if L < 1e-6:
        return
    ux, uy = (bx - ax) / L, (by - ay) / L
    t = 0.0
    while t < L:
        e = min(t + dash, L)
        d.line([ax + ux * t, ay + uy * t, ax + ux * e, ay + uy * e],
               fill=color, width=width)
        t = e + gap


def arrow(d, a, b, color, size=9):
    ax, ay = a
    bx, by = b
    L = math.hypot(bx - ax, by - ay)
    if L < 1e-6:
        return
    ux, uy = (bx - ax) / L, (by - ay) / L
    px, py = -uy, ux
    mx, my = (ax + bx) / 2, (ay + by) / 2
    poly = [(mx + ux * size, my + uy * size),
            (mx - ux * size / 2 + px * size * 0.6, my - uy * size / 2 + py * size * 0.6),
            (mx - ux * size / 2 - px * size * 0.6, my - uy * size / 2 - py * size * 0.6)]
    d.polygon(poly, fill=color, outline=(255, 255, 255, 230))


def route_pts(seq, pix):
    return [pix[i] for i in seq] + [pix[seq[0]]]


def draw_one(case, latlon, label, zmax=17):
    base, pix, z, mpp = basemap(latlon, zmax)
    span = base.size[0]
    canvas = Image.new("RGB", (span, span + HEAD + FOOT), "white")
    # 轻微压暗航拍，保证叠加的路线可读
    base = Image.blend(base, Image.new("RGB", base.size, (18, 24, 32)), 0.18)
    canvas.paste(base, (0, HEAD))
    d = ImageDraw.Draw(canvas, "RGBA")

    seq_e, seq_a = case["seq_eq"], case["seq_age"]
    A = [float(v) for v in case["A_max"]]
    amin, amax = min(A), max(A)

    # EQ：浅灰虚线（白描边）
    pe = route_pts(seq_e, pix)
    for a, b in zip(pe, pe[1:]):
        d.line([a, b], fill=(255, 255, 255, 150), width=7)
        dashed(d, a, b, EQ + (235,), width=3)

    # AGE：紫色实线 + 白描边 + 方向箭头
    pa = route_pts(seq_a, pix)
    d.line(pa, fill=(255, 255, 255, 235), width=8, joint="curve")
    d.line(pa, fill=AGE + (255,), width=4, joint="curve")
    for a, b in zip(pa, pa[1:]):
        arrow(d, a, b, AGE + (255,))

    # 点位：颜色 = A_max 严格程度
    n = case["n_age"]
    for i, (px, py) in enumerate(pix):
        t = (A[i] - amin) / (amax - amin + 1e-9)
        col = tuple(int(s * (1 - t) + e * t) for s, e in zip(STRICT, LOOSE))
        d.ellipse([px - 17, py - 17, px + 17, py + 17], fill=col + (255,),
                  outline=(255, 255, 255, 255), width=3)
        d.text((px - 6 if i < 9 else px - 11, py - 9), str(i + 1),
               font=F_X, fill=(255, 255, 255, 255))
        if n[i] > 1:
            d.rounded_rectangle([px + 12, py - 28, px + 40, py - 8], radius=5,
                                fill=(24, 30, 40, 225))
            d.text((px + 16, py - 26), "×%d" % n[i], font=F_X,
                   fill=(255, 214, 92, 255))
        d.text((px + 19, py + 6), "P%d" % (i + 1), font=F_X,
               fill=(255, 255, 255, 255), stroke_width=2,
               stroke_fill=(20, 26, 34, 230))

    # 比例尺
    L = 200.0 / mpp
    bx, by = 20, HEAD + span - 34
    d.rounded_rectangle([bx - 8, by - 24, bx + L + 76, by + 16], radius=6,
                        fill=(20, 26, 34, 205))
    d.line([bx, by, bx + L, by], fill=(255, 255, 255, 255), width=3)
    d.line([bx, by - 5, bx, by + 5], fill=(255, 255, 255, 255), width=2)
    d.line([bx + L, by - 5, bx + L, by + 5], fill=(255, 255, 255, 255), width=2)
    d.text((bx + L + 8, by - 9), "200 m", font=F_X, fill=(255, 255, 255, 255))

    # 标题栏
    hd = ImageDraw.Draw(canvas)
    hd.rectangle([0, 0, span, HEAD], fill="#FFFFFF")
    hd.text((18, 8), "%s · 标准十字路口实景 × 多路口对比仿真   |   η = %.1f" % (label, ETA),
            font=F_T, fill="#1B2430")
    hd.text((18, 40),
            "等权最短环 %.1f s  →  加权最短周期 %.1f s    每圈访问次数 n = %s" %
            (case["T_eq"], case["T_age"], list(n)),
            font=F_S, fill="#4A5563")

    # 图例栏
    hd.rectangle([0, HEAD + span, span, HEAD + span + FOOT], fill="#FFFFFF")
    hd.line([18, HEAD + span + 17, 62, HEAD + span + 17], fill=AGE, width=5)
    hd.text((70, HEAD + span + 7), "AGE 加权最短周期", font=F_S, fill="#333")
    for xx in range(258, 302, 16):
        hd.line([xx, HEAD + span + 17, xx + 10, HEAD + span + 17],
                fill="#9A9A9A", width=3)
    hd.text((310, HEAD + span + 7), "EQ 等权最短环", font=F_S, fill="#333")
    hd.ellipse([470, HEAD + span + 9, 488, HEAD + span + 27], fill=STRICT,
               outline="#FFF", width=2)
    hd.text((496, HEAD + span + 7), "阈值严", font=F_S, fill="#333")
    hd.ellipse([572, HEAD + span + 9, 590, HEAD + span + 27], fill=LOOSE,
               outline="#FFF", width=2)
    hd.text((598, HEAD + span + 7), "阈值松   ×k = 该点每圈访问 k 次",
            font=F_S, fill="#333")
    hd.text((18, HEAD + span + 38),
            "底图：Esri World Imagery（Esri, Maxar, Earthstar Geographics）｜"
            "坐标：OpenStreetMap WGS84｜路线：data/multi_scene_cross.json｜z=%d" % z,
            font=F_X, fill="#7A8290")
    return canvas


def main():
    sim = json.load(io.open(os.path.join(DATA, "multi_scene_cross.json"),
                            encoding="utf-8"))
    sc = json.load(io.open(os.path.join(DATA, "scenes_cross.json"),
                           encoding="utf-8"))
    cases = {c["scene"]: c for c in sim["cases"] if abs(c["eta"] - ETA) < 1e-9}
    ims = []
    for key in SCENE_CN:
        c = cases[key]
        latlon = [tuple(p) for p in sc[key]["latlon"]]
        zmax = ZOOM_OVERRIDE.get(key, 17)
        if zmax != 17:
            z, needs = zoom_tiles(latlon, zmax)
            have = sum(1 for k in needs if tile(k) is not None)
            if z != zmax or have < len(needs):
                print("  %s: z%d 瓦片不齐(%d/%d)，沿用 z17" %
                      (key, zmax, have, len(needs)), flush=True)
                zmax = 17
            else:
                print("  %s: 收紧视野 z%d（瓦片 %d/%d 全命中缓存）" %
                      (key, z, have, len(needs)), flush=True)
        im = draw_one(c, latlon, SCENE_CN[key], zmax)
        p = os.path.join(DST, "%s_路线叠加_eta17.jpg" % key)
        im.save(p, quality=92)
        ims.append((key, im))
        print("-> %s (%d 点, n=%s)" % (os.path.basename(p), len(c["n_age"]),
                                      c["n_age"]), flush=True)

    # 七场景一览拼图
    TW, TH = 620, 620
    cols = 2
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * TW, rows * (TH + 30)), "white")
    sd = ImageDraw.Draw(sheet)
    for i, (key, im) in enumerate(ims):
        t = im.resize((TW, int(im.height * TW / im.width)))
        t = t.crop((0, 0, TW, TH))
        x, y = (i % cols) * TW, (i // cols) * (TH + 30)
        sheet.paste(t, (x, y))
        sd.text((x + 8, y + TH + 5), "%s   η=1.7" % SCENE_CN[key],
                font=F_S, fill="#222")
    p = os.path.join(DST, "00_七场景路线叠加一览.jpg")
    sheet.save(p, quality=92)
    print("->", p, sheet.size, flush=True)


if __name__ == "__main__":
    main()
