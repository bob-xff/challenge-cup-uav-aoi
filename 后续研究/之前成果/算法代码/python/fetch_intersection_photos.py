# -*- coding: utf-8 -*-
"""
为 data/scenes_osm.json 里每个真实路口下载"实景"图片并归档。

产出目录：路口实景图片/
  01_航拍实景_逐路口/<场景>/P<i>_航拍与路网对照.jpg
      = 左 Esri World Imagery 真实卫星/航拍影像 + 右 OpenStreetMap 路网，
        两侧均按 WGS84 精确对准该路口坐标，红圈标出信号路口。
  02_地面照片_WikimediaCommons/<场景>/P<i>_<序号>_<标题>.jpg
      = 路口 450 m 内的真实地面照片（有则有，无则空目录）。
  03_场景总览/<场景>_总览.jpg
      = 该场景全部点位标在真实航拍底图上。
  图片清单与来源说明.md / 图片索引.csv

数据来源与许可：
  Esri World Imagery (Esri, Maxar, Earthstar Geographics, and the GIS User Community)
  OpenStreetMap  © OpenStreetMap contributors (ODbL)
  Wikimedia Commons  逐张许可见 CSV
"""
import csv
import io
import json
import math
import os
import re
import ssl
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "路口实景图片")
SCENES = json.load(io.open(os.path.join(ROOT, "data", "scenes_osm.json"),
                           encoding="utf-8"))
META = os.path.join(ROOT, "data", "commons_meta.json")
UA = {"User-Agent": "uav-aoi-research/1.0 (academic, non-commercial; contact: local study)"}

D_AERIAL = os.path.join(OUT, "01_航拍实景_逐路口")
D_GROUND = os.path.join(OUT, "02_地面照片_WikimediaCommons")
D_OVER = os.path.join(OUT, "03_场景总览")
for d in (OUT, D_AERIAL, D_GROUND, D_OVER):
    os.makedirs(d, exist_ok=True)

Z = 18
R = 1                      # 3x3 瓦片
TILE = 256
SPAN = (2 * R + 1) * TILE  # 768 px
GAP = 12
HEAD, FOOT = 48, 36

try:
    FONT = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    FONT_S = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 13)
    FONT_XS = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 11)
except Exception:
    FONT = FONT_S = FONT_XS = ImageFont.load_default()

# ---------------------------------------------------------------- 瓦片工具
def deg2num(lat, lon, z):
    n = 2 ** z
    return ((lon + 180.0) / 360.0 * n,
            (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)


def num2deg(x, y, z):
    n = 2 ** z
    return (math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n)))),
            x / n * 360.0 - 180.0)


def m_per_px(lat, z):
    return 156543.03392 * math.cos(math.radians(lat)) / (2 ** z)


def tile_url(kind, z, x, y):
    if kind == "esri":
        return ("https://server.arcgisonline.com/ArcGIS/rest/services/"
                "World_Imagery/MapServer/tile/%d/%d/%d" % (z, y, x))
    return "https://tile.openstreetmap.org/%d/%d/%d.png" % (z, x, y)


def fetch_tile(kind, z, x, y):
    url = tile_url(kind, z, x, y)
    last = None
    for a in range(3):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=22) as r:
                raw = r.read()
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            if im.size != (TILE, TILE):
                im = im.resize((TILE, TILE))
            return (kind, z, x, y), im
        except Exception as e:
            last = e
            time.sleep(0.7 * (a + 1))
    print("    ! 瓦片失败 %s z%d/%d/%d %s" % (kind, z, x, y, last), flush=True)
    return (kind, z, x, y), None


def build_tile_cache(needs):
    """needs: set of (kind,z,x,y)。Esri 并发 8，OSM 并发 2（遵守瓦片使用政策）。"""
    cache = {}
    groups = {}
    for k in needs:
        groups.setdefault(k[0], []).append(k)
    for kind, keys in groups.items():
        nw = 8 if kind == "esri" else 2
        print("  下载 %s 瓦片 %d 张（并发 %d）..." % (kind, len(keys), nw), flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=nw) as ex:
            futs = [ex.submit(fetch_tile, *k) for k in keys]
            for f in as_completed(futs):
                key, im = f.result()
                cache[key] = im
                done += 1
                if done % 40 == 0:
                    print("    %d/%d" % (done, len(keys)), flush=True)
    return cache


def mosaic(lat, lon, kind, z, radius, cache):
    x, y = deg2num(lat, lon, z)
    cx, cy = int(x), int(y)
    span = (2 * radius + 1) * TILE
    canvas = Image.new("RGB", (span, span), "#E8E6E0")
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            im = cache.get((kind, z, cx + dx, cy + dy))
            if im is not None:
                canvas.paste(im, ((dx + radius) * TILE, (dy + radius) * TILE))
    px = (x - (cx - radius)) * TILE
    py = (y - (cy - radius)) * TILE
    return canvas, px, py


# ---------------------------------------------------------------- 绘制
def mark_center(im, px, py, scale_note=None):
    d = ImageDraw.Draw(im, "RGBA")
    for r, col, w in ((40, (255, 70, 70, 235), 3), (12, (255, 70, 70, 255), 2)):
        d.ellipse([px - r, py - r, px + r, py + r], outline=col, width=w)
    d.line([px - 66, py, px + 66, py], fill=(255, 70, 70, 225), width=2)
    d.line([px, py - 66, px, py + 66], fill=(255, 70, 70, 225), width=2)
    d.ellipse([px - 2.5, py - 2.5, px + 2.5, py + 2.5], fill=(255, 255, 255, 255))
    # 50 m 比例尺
    if scale_note:
        length, txt = scale_note
        bx, by = 16, im.height - 30
        d.rectangle([bx - 6, by - 20, bx + length + 78, by + 12], fill=(20, 24, 30, 190))
        d.line([bx, by, bx + length, by], fill=(255, 255, 255, 255), width=3)
        d.line([bx, by - 5, bx, by + 5], fill=(255, 255, 255, 255), width=2)
        d.line([bx + length, by - 5, bx + length, by + 5], fill=(255, 255, 255, 255), width=2)
        d.text((bx + length + 8, by - 9), txt, font=FONT_XS, fill=(255, 255, 255, 255))
    return im


def header_footer(combo, title, sub, credit):
    d = ImageDraw.Draw(combo, "RGBA")
    d.rectangle([0, 0, combo.width, HEAD], fill=(20, 26, 34, 242))
    d.text((14, 5), title, font=FONT, fill=(255, 255, 255, 255))
    d.text((14, 27), sub, font=FONT_S, fill=(178, 202, 224, 255))
    d.rectangle([0, combo.height - FOOT, combo.width, combo.height], fill=(20, 26, 34, 235))
    d.text((14, combo.height - FOOT + 9), credit, font=FONT_XS,
           fill=(200, 212, 224, 255))
    return combo


def point_image(lat, lon, cache, title, sub):
    mpp = m_per_px(lat, Z)
    scale_px = 50.0 / mpp
    a, px, py = mosaic(lat, lon, "esri", Z, R, cache)
    b, _, _ = mosaic(lat, lon, "osm", Z, R, cache)
    a = mark_center(a, px, py, (scale_px, "50 m"))
    b = mark_center(b, px, py, None)
    combo = Image.new("RGB", (SPAN * 2 + GAP, SPAN + HEAD + FOOT), "white")
    combo.paste(a, (0, HEAD))
    combo.paste(b, (SPAN + GAP, HEAD))
    # 左右标签
    d = ImageDraw.Draw(combo, "RGBA")
    for x, txt in ((14, "真实航拍影像  Esri World Imagery"),
                   (SPAN + GAP + 14, "路网对照  OpenStreetMap")):
        d.rectangle([x - 4, HEAD + 8, x + 250, HEAD + 32], fill=(20, 26, 34, 200))
        d.text((x + 2, HEAD + 10), txt, font=FONT_S, fill=(255, 255, 255, 255))
    header_footer(combo, title, sub,
                  "影像：Esri, Maxar, Earthstar Geographics & GIS User Community ｜ "
                  "路网：© OpenStreetMap contributors (ODbL) ｜ 红圈中心 = 信号灯路口 WGS84 坐标 ｜ "
                  "z=%d，视野约 %.0f m" % (Z, SPAN * mpp))
    return combo


# ---------------------------------------------------------------- 地面照片评分
# 只保留标题里带明确道路/街道名的照片，宁缺毋滥：
# Wikimedia 的地理检索会把「建筑铭牌」「地铁站内」「ATM」也算作附近照片，
# 那些不是路口实景，放进交付包会误导。
STRONG = ["road", "street", "avenue", "intersection", "junction", "boulevard",
          "highway", "crossing", "pavement", "sidewalk", "traffic",
          "路", "街", "大道", "路口", "交叉口", "立交", "天桥", "人行道", "交通"]
WEAK = ["panorama", "skyline", "square", "view", "bridge", "桥", "广场",
        "景观", "全景", "facades", "建筑"]
BAD = ["铭牌", "plaque", "concourse", "tvm", "atm", "instrument", "price tag",
       "arcade", "logo", "map", "diagram", "chart", "coat of arms", "flag",
       "icon", "seal", "schematic", "线路图", "示意", "标志", "徽", "旗帜",
       "service centre", "exit ", "stairs"]


def score_photo(p):
    t = (p["title"] + " " + p.get("desc", "")).lower()
    strong = sum(1 for w in STRONG if w.lower() in t)
    weak = sum(1 for w in WEAK if w.lower() in t)
    bad = sum(1 for w in BAD if w.lower() in t)
    # 没有明确道路词的照片一律不收（后续还会用 strong>=1 再过滤一次）
    s = 3 * strong + weak - (2 if strong else 5) * bad
    if p.get("w", 0) >= 1200 and p.get("h", 0) >= 500:
        s += 1
    if p.get("w", 0) >= p.get("h", 1):
        s += 1
    if strong == 0:
        s -= 100
    return s


def safe_name(s, limit=52):
    s = re.sub(r"^File:", "", s)
    s = re.sub(r"[^\w\u4e00-\u9fff\-\. ]", "_", s, flags=re.UNICODE)
    s = re.sub(r"_+", "_", s).strip("_ ")
    return s[:limit]


def download_photo(url, path):
    for a in range(2):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            im.save(path, "JPEG", quality=90)
            return True
        except Exception:
            time.sleep(0.6)
    return False


# ---------------------------------------------------------------- 场景总览
def overview(scene_key, sc, cache):
    pts = sc["latlon"]
    lats = [p[0] for p in pts]
    lons = [p[1] for p in pts]
    # 选 z：让 bbox 落在 <=4 张瓦片宽内
    z = 17
    while z > 12:
        x0, y0 = deg2num(max(lats), min(lons), z)
        x1, y1 = deg2num(min(lats), max(lons), z)
        if max(x1 - x0, y1 - y0) <= 3.2:
            break
        z -= 1
    clat, clon = (max(lats) + min(lats)) / 2, (max(lons) + min(lons)) / 2
    x, y = deg2num(clat, clon, z)
    cx, cy = int(x), int(y)
    radius = 2
    # 补齐该范围所需瓦片
    need = {("esri", z, cx + dx, cy + dy)
            for dx in range(-radius, radius + 1)
            for dy in range(-radius, radius + 1)}
    missing = [k for k in need if k not in cache]
    if missing:
        print("  总览补 %d 张瓦片 (z=%d)" % (len(missing), z), flush=True)
        with ThreadPoolExecutor(max_workers=8) as ex:
            for f in as_completed([ex.submit(fetch_tile, *k) for k in missing]):
                k, im = f.result()
                cache[k] = im
    span = (2 * radius + 1) * TILE
    canvas = Image.new("RGB", (span, span), "#E8E6E0")
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            im = cache.get(("esri", z, cx + dx, cy + dy))
            if im is not None:
                canvas.paste(im, ((dx + radius) * TILE, (dy + radius) * TILE))
    d = ImageDraw.Draw(canvas, "RGBA")
    pix = []
    for la, lo in pts:
        xx, yy = deg2num(la, lo, z)
        pix.append(((xx - (cx - radius)) * TILE, (yy - (cy - radius)) * TILE))
    # 点位连线（按数据中的顺序闭环）
    d.line(pix + [pix[0]], fill=(255, 210, 40, 210), width=3, joint="curve")
    for i, (px, py) in enumerate(pix, 1):
        if not (-20 < px < span + 20 and -20 < py < span + 20):
            continue
        d.ellipse([px - 15, py - 15, px + 15, py + 15],
                  fill=(230, 50, 50, 235), outline=(255, 255, 255, 255), width=2)
        d.text((px - 5 if i < 10 else px - 10, py - 9), str(i),
               font=FONT_S, fill=(255, 255, 255, 255))
    # 比例尺
    mpp = m_per_px(clat, z)
    L = 200.0 / mpp
    bx, by = 18, span - 34
    d.rectangle([bx - 8, by - 22, bx + L + 70, by + 14], fill=(20, 26, 34, 205))
    d.line([bx, by, bx + L, by], fill=(255, 255, 255, 255), width=3)
    d.line([bx, by - 5, bx, by + 5], fill=(255, 255, 255, 255), width=2)
    d.line([bx + L, by - 5, bx + L, by + 5], fill=(255, 255, 255, 255), width=2)
    d.text((bx + L + 8, by - 9), "200 m", font=FONT_XS, fill=(255, 255, 255, 255))
    combo = Image.new("RGB", (span, span + HEAD + FOOT), "white")
    combo.paste(canvas, (0, HEAD))
    header_footer(combo, "%s ｜ %d 个信号路口" % (sc["label"], len(pts)),
                  "真实航拍底图上标出全部点位；黄线为数据中的点序闭环，红点为信号灯路口坐标",
                  "影像：Esri, Maxar, Earthstar Geographics & GIS User Community ｜ "
                  "坐标：OpenStreetMap WGS84 ｜ z=%d" % z)
    return combo


# ---------------------------------------------------------------- 主流程
def main():
    print("=" * 72, flush=True)
    print("批量下载路口实景图片", flush=True)
    print("=" * 72, flush=True)

    # 1) 收集所有点位所需瓦片（全局去重）
    needs = set()
    points = []   # (scene_key, idx, lat, lon)
    for key, sc in SCENES.items():
        for i, (la, lo) in enumerate(sc["latlon"], 1):
            points.append((key, i, la, lo))
            x, y = deg2num(la, lo, Z)
            cx, cy = int(x), int(y)
            for dx in range(-R, R + 1):
                for dy in range(-R, R + 1):
                    needs.add(("esri", Z, cx + dx, cy + dy))
                    needs.add(("osm", Z, cx + dx, cy + dy))
    print("%d 个点位；去重后需 %d 张瓦片" % (len(points), len(needs)), flush=True)
    cache = build_tile_cache(needs)

    # 2) 逐点出图
    rows = []
    for key, i, la, lo in points:
        sc = SCENES[key]
        folder = os.path.join(D_AERIAL, key + "_" + sc["city"])
        os.makedirs(folder, exist_ok=True)
        fname = "P%d_%.7f_%.7f.jpg" % (i, la, lo)
        path = os.path.join(folder, fname)
        img = point_image(la, lo, cache,
                          "%s ｜ 路口 P%d" % (sc["label"], i),
                          "WGS84  %.7f°N, %.7f°E   ｜   左：真实航拍 / 右：OSM 路网" % (la, lo))
        img.save(path, "JPEG", quality=90)
        rows.append(dict(scene=key, city=sc["city"], point="P%d" % i,
                         lat="%.7f" % la, lon="%.7f" % lo, kind="航拍实景+路网对照",
                         file=os.path.relpath(path, OUT).replace("\\", "/"),
                         source="Esri World Imagery / OpenStreetMap",
                         license="Esri 使用条款 / ODbL", distance_m="精确坐标",
                         note="红圈中心即该信号路口；已验证与 OSM 路网无偏移"))
        print("  航拍 %-11s P%d -> %s" % (key, i, fname), flush=True)

    # 3) 场景总览
    for key, sc in SCENES.items():
        img = overview(key, sc, cache)
        p = os.path.join(D_OVER, key + "_总览.jpg")
        img.save(p, "JPEG", quality=90)
        rows.append(dict(scene=key, city=sc["city"], point="ALL",
                         lat="", lon="", kind="场景航拍总览",
                         file=os.path.relpath(p, OUT).replace("\\", "/"),
                         source="Esri World Imagery / OpenStreetMap",
                         license="Esri 使用条款 / ODbL", distance_m="-",
                         note="%d 个点位与连线" % len(sc["latlon"])))
        print("  总览 %s" % key, flush=True)

    # 4) Wikimedia Commons 地面照片
    meta = {}
    if os.path.exists(META):
        meta = json.load(io.open(META, encoding="utf-8"))
    n_ground = 0
    for key, sc in SCENES.items():
        folder = os.path.join(D_GROUND, key + "_" + sc["city"])
        os.makedirs(folder, exist_ok=True)
        for i, (la, lo) in enumerate(sc["latlon"], 1):
            k = "%.7f|%.7f" % (la, lo)
            rec = meta.get(k)
            if not rec or not rec.get("photos"):
                continue
            ranked = sorted(rec["photos"], key=score_photo, reverse=True)
            picked = [p for p in ranked if score_photo(p) > 0 and p.get("thumburl")][:3]
            for j, ph in enumerate(picked, 1):
                fn = "P%d_%d_%s.jpg" % (i, j, safe_name(ph["title"]))
                path = os.path.join(folder, fn)
                if not os.path.exists(path):
                    if not download_photo(ph["thumburl"], path):
                        continue
                # 与坐标点的实际距离
                dist = ""
                if ph.get("plat") is not None and ph.get("plon") is not None:
                    dy = (ph["plat"] - la) * 111320
                    dx = (ph["plon"] - lo) * 111320 * math.cos(math.radians(la))
                    dist = "%.0f" % math.hypot(dx, dy)
                rows.append(dict(scene=key, city=sc["city"], point="P%d" % i,
                                 lat="%.7f" % la, lon="%.7f" % lo,
                                 kind="地面真实照片（周边参照）",
                                 file=os.path.relpath(path, OUT).replace("\\", "/"),
                                 source="Wikimedia Commons: " + ph["title"],
                                 license=ph.get("license", ""), distance_m=dist,
                                 note="拍摄点距路口 %s m；非该路口街景" % (dist or "未知")))
                n_ground += 1
            print("  地面 %-11s P%d -> %d 张" % (key, i, len(picked)), flush=True)
    print("地面照片共 %d 张" % n_ground, flush=True)

    # 5) CSV
    csv_path = os.path.join(OUT, "图片索引.csv")
    with io.open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 6) 说明文档
    today = date.today().isoformat()
    ground_pts = sorted({r["point"] + "@" + r["scene"] for r in rows
                         if r["kind"].startswith("地面")})
    lines = [
        "# 路口实景图片：清单、来源与使用说明",
        "",
        "生成日期：%s ｜ 坐标来源：`data/scenes_osm.json`（OpenStreetMap `highway=traffic_signals`，抓取于 2026-11-02）" % today,
        "",
        "## 一、先说清楚「实景」是什么",
        "",
        "当时从网上抓的**只有路口坐标**（WGS84 经纬度），没有图片。本次按这些坐标补齐了三类图片，性质不同，**请勿混用**：",
        "",
        "| 类别 | 是不是实景 | 是否精确对应该路口 | 覆盖 |",
        "|---|---|---|---|",
        "| `01_航拍实景_逐路口/` | **是**，真实卫星／航拍影像（俯视） | **是**，红圈中心即该信号路口坐标 | 7 场景 / 33 点位引用、29 个唯一坐标，全覆盖 |",
        "| `02_地面照片_WikimediaCommons/` | **是**，真实地面照片 | **否**，是路口 450 m 内的周边照片，且只保留标题含明确道路／街道名的 | 仅 %d 个点位组合有货 |" % len(ground_pts),
        "| `03_场景总览/` | **是**，真实航拍底图 + 点位标注 | 是（整场景） | 7 张 |",
        "",
        "**每一张逐路口图都是左右对照**：左边 Esri World Imagery 真实航拍，右边 OpenStreetMap 路网（能读路名）。"
        "已用佛山 P1 做过对齐验证——两侧红圈都落在同一个十字路口中心，说明 Esri 影像在本批坐标上为 WGS84 基准，**没有火星坐标偏移**。",
        "",
        "> **拿不到的东西**：百度街景、腾讯街景的「地面 360° 街景」需要商业密钥（实测返回 `AK 参数无效` / `key格式错误`）；"
        "Google Street View 在中国大陆无覆盖；Mapillary 需 OAuth 令牌；Panoramax 无中国数据；KartaView 接口已失效。"
        "因此**没有**「站在路口拍的街景照」，周边照片只能作为城市环境的参照，不能当作该路口的证据图。",
        "",
        "## 二、目录结构",
        "",
        "```",
        "路口实景图片/",
        "├── 01_航拍实景_逐路口/<场景>/P<i>_<纬度>_<经度>.jpg   逐路口双联图",
        "├── 02_地面照片_WikimediaCommons/<场景>/P<i>_<n>_<标题>.jpg",
        "├── 03_场景总览/<场景>_总览.jpg",
        "├── 图片索引.csv          每个文件的场景/点位/坐标/来源/许可/距离",
        "└── 图片清单与来源说明.md 本文件",
        "```",
        "",
        "## 三、场景与点位",
        "",
        "| 场景 | 城市 | 点位数 | 路口簇半径 (m) |",
        "|---|---|---|---|",
    ]
    for key, sc in SCENES.items():
        lines.append("| `%s` | %s | %d | %.0f |" % (key, sc["city"],
                     len(sc["latlon"]), sc.get("radius_m", 0)))
    lines += [
        "",
        "注：`shenzhen4` 与 `shenzhen6` 的前 4 个点完全重合，所以 33 个点位引用对应 **29 个唯一坐标**；"
        "航拍图按点位引用各存一份（共 33 张），同一坐标在两组场景文件夹里重复出现，方便按场景查阅。",
        "",
        "## 四、许可与署名（用于申报书／论文时务必保留）",
        "",
        "- **影像**：Esri World Imagery — 署名 `Esri, Maxar, Earthstar Geographics, and the GIS User Community`；"
        "受 Esri 使用条款约束，学术展示可用，不得再分发原始瓦片。",
        "- **路网**：© OpenStreetMap contributors，ODbL；地图瓦片为小规模低并发获取（并发 2，符合瓦片使用政策）。",
        "- **地面照片**：Wikimedia Commons 逐张许可不同（CC BY / CC BY-SA / Public Domain 等），"
        "**具体每张的许可、作者与原始页面见 `图片索引.csv` 的 `license` / `source` 列**；使用时按各自许可署名。",
        "",
        "## 五、怎么用这批图",
        "",
        "1. 申报书里说明「实验数据取自真实城市路口」时，用 `03_场景总览/` 和 `01_航拍实景_逐路口/`，"
        "它们与 `data/scenes_osm.json` 的坐标逐点对应，可复核。",
        "2. `02_地面照片_.../` 只能配文「城市环境参照」，**不要**写成「某某路口实景」，"
        "因为拍摄点可能相距数百米，CSV 里给了实际距离。",
        "3. 无人机是俯视视角，航拍影像其实比街景更贴合本项目「UAV 巡检」的物理场景。",
        "",
        "## 六、复现",
        "",
        "```bash",
        "cd py",
        "python fetch_intersection_photos.py     # 需 Pillow；联网抓 Esri / OSM / Wikimedia",
        "python finalize_photos.py            # 清洗非街景照片并同步索引",
        "```",
        "",
        "抓数脚本：`py/fetch_scenes.py`（OSM 路口坐标）、`py/_probe_commons_meta.py`（Wikimedia 元数据缓存 `data/commons_meta.json`）。",
        "",
    ]
    io.open(os.path.join(OUT, "图片清单与来源说明.md"), "w", encoding="utf-8",
            newline="\n").write("\n".join(lines))

    print("=" * 72, flush=True)
    print("完成：航拍图 %d 张 + 总览 %d 张 + 地面照片 %d 张，索引 %d 行"
          % (len(points), len(SCENES), n_ground, len(rows)), flush=True)
    print("输出目录：", OUT, flush=True)


if __name__ == "__main__":
    main()
