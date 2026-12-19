# -*- coding: utf-8 -*-
"""
把 find_cross_junctions.py 筛出的「经典标准十字路口」画成实景图片包。

双联图：左 = Esri 真实卫星/航拍影像；右 = 由 Overpass 路网矢量自绘的路网图
        （不下载 OSM 瓦片——tile.openstreetmap.org 限流严重，且自绘能高亮
         相交的两条具名道路、直接标出路名与四臂夹角）。
其余：场景总览、全部合格路口一览拼图、坐标 CSV、说明文档。

瓦片逐张落盘到 data/tile_cache_cross/，中断后可续跑。
"""
import csv
import io
import json
import math
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image, ImageDraw, ImageOps

import fetch_intersection_photos as F

ROOT = F.ROOT
OUT = os.path.join(ROOT, "路口实景图片_标准十字路口")
D_POINT = os.path.join(OUT, "01_逐路口双联图")
D_OVER = os.path.join(OUT, "02_场景总览")
TCACHE = os.path.join(ROOT, "data", "tile_cache_cross")
RAW = os.path.join(ROOT, "data", "osm_cross_raw")
for d in (OUT, D_POINT, D_OVER, TCACHE):
    os.makedirs(d, exist_ok=True)

DATA = json.load(io.open(os.path.join(ROOT, "data", "cross_junctions.json"),
                         encoding="utf-8"))


# ---------------------------------------------------------------- 数据
def build_points():
    pts = []
    for key, sc in DATA.items():
        nm = sc.get("selected_names") or [[] for _ in sc["selected"]]
        for i, (la, lo) in enumerate(sc["selected"], 1):
            r = next((x for x in sc["all_cross"]
                      if abs(x["lat"] - la) < 1e-6 and abs(x["lon"] - lo) < 1e-6),
                     None)
            pts.append(dict(
                scene=key, city=sc["city"], label=sc["label"], idx=i,
                lat=la, lon=lo,
                road=" / ".join(nm[i - 1]) if i - 1 < len(nm) else "",
                names=list(nm[i - 1]) if i - 1 < len(nm) else [],
                gaps=r["gaps"] if r else [],
                signal=r["signal"] if r else 0))
    return pts


def load_ways(scene_key):
    p = os.path.join(RAW, scene_key + ".json")
    j = json.load(io.open(p, encoding="utf-8"))
    return [(el["geometry"], el.get("tags", {}))
            for el in j.get("elements", [])
            if el["type"] == "way" and "geometry" in el]


# ---------------------------------------------------------------- 瓦片
def tpath(k):
    return os.path.join(TCACHE, "%s_%d_%d_%d.png" % k)


def fast_tile(k):
    """短超时 + 少重试：避免个别慢请求长期占住并发槽。"""
    kind, z, x, y = k
    url = F.tile_url(kind, z, x, y)
    for a in range(3):
        try:
            req = urllib.request.Request(url, headers=F.UA)
            with urllib.request.urlopen(req, timeout=6) as r:
                raw = r.read()
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            if im.size != (F.TILE, F.TILE):
                im = im.resize((F.TILE, F.TILE))
            return k, im
        except Exception:
            time.sleep(0.1)
    return k, None


def overview_needs(sc):
    """与 F.overview 内部同款 z/瓦片计算，提前把总览瓦片一并下好。"""
    pts = sc["selected"]
    lats, lons = [p[0] for p in pts], [p[1] for p in pts]
    z = 17
    while z > 12:
        x0, y0 = F.deg2num(max(lats), min(lons), z)
        x1, y1 = F.deg2num(min(lats), max(lons), z)
        if max(x1 - x0, y1 - y0) <= 3.2:
            break
        z -= 1
    clat, clon = (max(lats) + min(lats)) / 2, (max(lons) + min(lons)) / 2
    x, y = F.deg2num(clat, clon, z)
    cx, cy = int(x), int(y)
    return {("esri", z, cx + dx, cy + dy)
            for dx in range(-2, 3) for dy in range(-2, 3)}


def ensure_tiles(needs, nw=32):
    """逐张落盘，中断可续；最多 3 轮补齐失败瓦片。

    加速要点：只请求未命中的瓦片、短超时快速失败、高并发填满带宽、
    每张成功立刻落盘（下次运行直接命中，不再联网）。
    """
    cache = {}
    for k in needs:
        p = tpath(k)
        if os.path.exists(p):
            try:
                cache[k] = Image.open(p).convert("RGB")
            except Exception:
                pass
    print("瓦片 %d 张（本地已有 %d / 待下 %d）" %
          (len(needs), len(cache), len(needs) - len(cache)), flush=True)
    for rnd in range(3):
        missing = [k for k in needs if k not in cache]
        if not missing:
            break
        print("  第 %d 轮下载 %d 张（并发 %d）..." % (rnd + 1, len(missing), nw),
              flush=True)
        with ThreadPoolExecutor(max_workers=nw) as ex:
            futs = {ex.submit(fast_tile, k): k for k in missing}
            done = 0
            for fut in as_completed(futs):
                k = futs[fut]
                try:
                    _, im = fut.result()
                except Exception:
                    im = None
                if im is not None:
                    im.save(tpath(k))
                    cache[k] = im
                done += 1
                if done % 50 == 0:
                    print("    %d/%d" % (done, len(missing)), flush=True)
    print("  最终可用瓦片 %d/%d" % (len(cache), len(needs)), flush=True)
    return cache


# ---------------------------------------------------------------- 矢量路网
HW_WIDTH = {"motorway": 11, "trunk": 10, "primary": 9,
            "secondary": 8, "tertiary": 7, "residential": 4,
            "unclassified": 4, "living_street": 3, "pedestrian": 3}


def vector_map(lat, lon, ways, names, road_label, gaps):
    """以 (lat,lon) 为中心，用 OSM 路网矢量画一张与左图严格同视野的路网图。"""
    canvas = Image.new("RGB", (F.SPAN, F.SPAN), "#F4F2EC")
    d = ImageDraw.Draw(canvas, "RGBA")

    x0, y0 = F.deg2num(lat, lon, F.Z)
    cx, cy = int(x0), int(y0)
    pcx = (x0 - (cx - F.R)) * F.TILE
    pcy = (y0 - (cy - F.R)) * F.TILE

    def pix(la, lo):
        xx, yy = F.deg2num(la, lo, F.Z)
        return ((xx - (cx - F.R)) * F.TILE, (yy - (cy - F.R)) * F.TILE)

    # 100 m 参考网格
    step = 100.0 / F.m_per_px(lat, F.Z)
    gx = pcx % step
    while gx < F.SPAN:
        d.line([(gx, 0), (gx, F.SPAN)], fill=(60, 70, 85, 22), width=1)
        gx += step
    gy = pcy % step
    while gy < F.SPAN:
        d.line([(0, gy), (F.SPAN, gy)], fill=(60, 70, 85, 22), width=1)
        gy += step

    hot = set(names)
    for g, tags in ways:
        if len(g) < 2:
            continue
        pts = [pix(p["lat"], p["lon"]) for p in g]
        if all(not (-80 < x < F.SPAN + 80 and -80 < y < F.SPAN + 80)
               for x, y in pts):
            continue
        is_hot = tags.get("name") in hot
        w = HW_WIDTH.get(tags.get("highway", ""), 3)
        if is_hot:
            d.line(pts, fill=(255, 255, 255, 230), width=w + 6, joint="curve")
            d.line(pts, fill=(214, 88, 42, 245), width=w + 2, joint="curve")
        else:
            d.line(pts, fill=(126, 136, 150, 165), width=w, joint="curve")

    # 中心准线与红圈
    d.line([pcx - 66, pcy, pcx + 66, pcy], fill=(255, 70, 70, 225), width=2)
    d.line([pcx, pcy - 66, pcx, pcy + 66], fill=(255, 70, 70, 225), width=2)
    for r, col, w in ((40, (255, 70, 70, 235), 3), (12, (255, 70, 70, 255), 2)):
        d.ellipse([pcx - r, pcy - r, pcx + r, pcy + r], outline=col, width=w)

    # 信息条：相交道路 + 四臂夹角
    lines = [road_label]
    if gaps:
        lines.append("四臂夹角 " + " / ".join("%.1f°" % g for g in gaps))
    d.rectangle([12, F.SPAN - 66, F.SPAN - 12, F.SPAN - 12],
                fill=(20, 26, 34, 214))
    for i, txt in enumerate(lines):
        d.text((22, F.SPAN - 60 + i * 22), txt[:52], font=F.FONT_S,
               fill=(240, 244, 250, 255))
    return canvas, (pcx, pcy)


def point_image(p, cache, ways):
    lat, lon = p["lat"], p["lon"]
    mpp = F.m_per_px(lat, F.Z)
    scale_px = 50.0 / mpp

    a, px, py = F.mosaic(lat, lon, "esri", F.Z, F.R, cache)
    a = F.mark_center(a, px, py, (scale_px, "50 m"))
    b, (px2, py2) = vector_map(lat, lon, ways, p["names"], p["road"], p["gaps"])
    b = F.mark_center(b, px2, py2, None)

    combo = Image.new("RGB", (F.SPAN * 2 + F.GAP, F.SPAN + F.HEAD + F.FOOT), "white")
    combo.paste(a, (0, F.HEAD))
    combo.paste(b, (F.SPAN + F.GAP, F.HEAD))
    d = ImageDraw.Draw(combo, "RGBA")
    for x, txt in ((14, "真实航拍影像  Esri World Imagery"),
                   (F.SPAN + F.GAP + 14, "路网矢量  OpenStreetMap")):
        d.rectangle([x - 4, F.HEAD + 8, x + 300, F.HEAD + 32],
                    fill=(20, 26, 34, 200))
        d.text((x + 2, F.HEAD + 10), txt, font=F.FONT_S,
               fill=(255, 255, 255, 255))

    F.header_footer(
        combo,
        "%s ｜ P%d 标准十字路口  %s" % (p["city"], p["idx"], p["road"]),
        "OSM 拓扑判定：两条具名道路正交相交、四臂齐全、非环岛/立交 ｜ "
        "WGS84 %.7f, %.7f ｜ 信号控制：%s" %
        (lat, lon, "是" if p["signal"] else "未标注"),
        "影像：Esri, Maxar, Earthstar Geographics & GIS User Community ｜ "
        "路网：© OpenStreetMap contributors (ODbL) ｜ 红圈 = 路口中心 ｜ "
        "z=%d，视野约 %.0f m" % (F.Z, F.SPAN * mpp))
    return combo


# ---------------------------------------------------------------- 主流程
def main():
    pts = build_points()
    print("共 %d 个合格十字路口，%d 个场景" % (len(pts), len(DATA)), flush=True)

    needs = set()
    for p in pts:
        x, y = F.deg2num(p["lat"], p["lon"], F.Z)
        cx, cy = int(x), int(y)
        for dx in range(-F.R, F.R + 1):
            for dy in range(-F.R, F.R + 1):
                needs.add(("esri", F.Z, cx + dx, cy + dy))
    # 场景总览所需 z=17 瓦片一并预下，避免 F.overview 内部用慢速 fetch 补图
    for key, sc in DATA.items():
        needs |= overview_needs(sc)
    cache = ensure_tiles(needs)

    ways_by_scene = {}
    for p in pts:
        key = p["scene"]
        if key not in ways_by_scene:
            ways_by_scene[key] = load_ways(key)
        sd = os.path.join(D_POINT, "%s_%s" % (key, p["city"]))
        os.makedirs(sd, exist_ok=True)
        path = os.path.join(sd, "P%d_%.7f_%.7f.jpg" % (p["idx"], p["lat"], p["lon"]))
        if not os.path.exists(path):
            point_image(p, cache, ways_by_scene[key]).save(path, quality=92)
        p["file"] = path
        p["rel"] = os.path.relpath(path, OUT).replace("\\", "/")
    print("逐路口双联图 %d 张完成" % len(pts), flush=True)

    for key, sc in DATA.items():
        fake = dict(latlon=sc["selected"], label=sc["label"] + "（标准十字路口版）")
        F.overview(key, fake, cache).save(
            os.path.join(D_OVER, key + "_总览.jpg"), quality=92)
    print("场景总览 %d 张完成" % len(DATA), flush=True)

    TW, TH, CELL = 300, 300, 344
    cols = 5
    rows = (len(pts) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * TW, rows * CELL), "#FFFFFF")
    dr = ImageDraw.Draw(canvas)
    for i, p in enumerate(pts):
        im = Image.open(p["file"]).convert("RGB")
        cx, cy = F.SPAN // 2, F.HEAD + F.SPAN // 2
        crop = im.crop((cx - 190, cy - 190, cx + 190, cy + 190))
        t = crop.resize((TW - 6, TH - 6))
        x, y = (i % cols) * TW + 3, (i // cols) * CELL + 3
        canvas.paste(t, (x, y))
        dr.text((x + 4, y + TH - 2), "%s  P%d" % (p["scene"], p["idx"]),
                fill="#111111", font=F.FONT_XS)
        dr.text((x + 4, y + TH + 13), p["road"][:26],
                fill="#444444", font=F.FONT_XS)
    canvas.save(os.path.join(OUT, "03_全部合格路口一览.jpg"), quality=92)
    print("一览拼图完成", flush=True)

    csv_path = os.path.join(OUT, "路口坐标.csv")
    with io.open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["场景", "城市", "点号", "相交道路", "四臂夹角(度)",
                    "信号控制", "纬度", "经度", "图片相对路径"])
        for p in pts:
            w.writerow([p["scene"], p["city"], "P%d" % p["idx"], p["road"],
                        "/".join("%.1f" % g for g in p["gaps"]),
                        "是" if p["signal"] else "未标注",
                        "%.7f" % p["lat"], "%.7f" % p["lon"], p["rel"]])
    print("->", csv_path, flush=True)

    lines = []
    lines.append("# 经典标准十字路口 · 实景图片包\n")
    lines.append("> 本包是对 `路口实景图片/` 的**形态重选版**：原包按 `highway=traffic_signals` "
                 "节点取点，实际混入了环岛、立交、斜交与路段中间的信号灯；"
                 "本包只保留拓扑与几何上成立的标准十字路口。\n")
    lines.append("## 一、判定标准（OSM 路网拓扑自动判定）\n")
    lines.append("找到被 **≥2 条不同名称的具名道路共享**的节点，取每条道路在节点"
                 "两侧各延伸约 42 m 的出射方向。同时满足以下 5 条才收：\n")
    lines.append("| # | 条件 | 排除对象 |")
    lines.append("|---|---|---|")
    lines.append("| 1 | 出射方向聚成恰好 4 条臂 | T 型三岔、L 型、五路及畸形多路 |")
    lines.append("| 2 | 4 条臂两两对径（φ3−φ1、φ4−φ2 ≈ 180°±28°） | 断头路、错位路口 |")
    lines.append("| 3 | 相邻臂夹角 65°~115° | 斜交、锐角 Y 型 |")
    lines.append("| 4 | 该节点上无 `junction=roundabout` / `bridge` / 非 0 `layer` | 环岛、立交、高架 |")
    lines.append("| 5 | 至少 2 个不同道路名 | 同一条路折弯被误判成十字 |")
    lines.append("")
    lines.append("40 m 内有 `highway=traffic_signals` 节点的记为「信号控制十字」，"
                 "选点时优先；最后按 45 m 聚类去重。实测入选路口的四臂夹角普遍在 88°~92°。\n")
    lines.append("## 二、交付内容\n")
    lines.append("| 文件 | 数量 | 说明 |")
    lines.append("|---|---|---|")
    lines.append("| `01_逐路口双联图/` | %d 张 | 左 Esri 真实航拍 / 右 OSM 路网矢量自绘，"
                 "橙色高亮相交的两条道路，红圈 = 路口中心，50 m 比例尺 |" % len(pts))
    lines.append("| `02_场景总览/` | %d 张 | 场景全部点位落在真实航拍底图上 |" % len(DATA))
    lines.append("| `03_全部合格路口一览.jpg` | 1 张 | %d 个路口缩略拼图，一眼验收形态 |" % len(pts))
    lines.append("| `路口坐标.csv` | %d 行 | 逐点 WGS84 坐标、相交道路、四臂夹角 |" % len(pts))
    lines.append("| `04_实景叠加仿真路线/` | 8 张 | 真实航拍底图上叠加仿真求得的 AGE 加权巡飞路线与 EQ 等权路线 |")
    lines.append("| `_复核_换点后放大.png` | 1 张 | 目视复核替换点的放大验收图 |")
    lines.append("")
    lines.append("右侧路网不是瓦片截图，而是用 Overpass 缓存的 way 几何按同一投影自绘，"
                 "因此与左图严格同视野，且能标出路名和夹角。\n")
    lines.append("## 三、各场景明细\n")
    lines.append("| 场景 | 合格十字总数 | 本包选用 | 选用的相交道路 |")
    lines.append("|---|---|---|---|")
    for key, sc in DATA.items():
        sel = sc["selected"]
        nm = sc.get("selected_names") or [[] for _ in sel]
        roads = "; ".join(" / ".join(nm[i]) if i < len(nm) else "—"
                          for i in range(len(sel)))
        lines.append("| %s | %d | %d | %s |" %
                     (sc["label"], len(sc["all_cross"]), len(sel), roads))
    lines.append("")
    lines.append("选点规则：优先信号控制路口；同场景内任两点间距 ≥ 90 m，"
                 "闭环总长尽量小（紧凑、适合单 UAV 巡飞）。"
                 "佛山与深圳两组自动形成规整 2×2 方格网，"
                 "正是交通网里「经典四路口」的形态。\n")
    lines.append("初选后对全部 33 张航拍做过逐张目视复核，替换掉立交/快速路、"
                 "斜交多路与老城窄巷共 11 处；换点限制在**原位 900 m 以内**，"
                 "避免场景半径被拉大而与仿真失去可比性。"
                 "杭州西湖片区 OSM 标准十字仅 7 个，最终取天目山路沿线四处，"
                 "属大跨度走廊型边界对照，已在结合说明中标注。\n")
    lines.append("## 四、与多路口对比仿真的结合\n")
    lines.append("- 本包 33 个点位独立存于 `data/cross_junctions.json`，"
                 "并同步生成同 schema 的 `data/scenes_cross.json`，"
                 "供 `py/multi_scene.py --scenes scenes_cross.json` 直接调用，"
                 "重跑 7 场景 × 5 档 η × 5 策略 = 175 组对照。\n")
    lines.append("- 原有 `data/scenes_osm.json`、`data/multi_scene.csv` 与 "
                 "`figures/multi/` 完整保留未动，作为「不等距真实路网」基线；"
                 "两套口径的差异与结论见 "
                 "`figures/multi_cross/标准十字路口与仿真结合说明.md`。\n")
    lines.append("- 每个场景的实景航拍总览上叠加了仿真求得的最优巡飞路线，"
                 "见 `04_实景叠加仿真路线/`。\n")
    lines.append("- **注意**：佛山/深圳两组是规整 2×2 方格网，会削弱"
                 "「不等距路网」这一变量，因此两套结果必须并列报告，不能互相替代。\n")
    lines.append("## 五、数据来源与许可\n")
    lines.append("- 航拍影像：Esri World Imagery（Esri, Maxar, Earthstar Geographics "
                 "and the GIS User Community），需署名。")
    lines.append("- 路网与坐标：© OpenStreetMap contributors，ODbL。")
    lines.append("- 坐标基准：WGS84。Esri 影像与 OSM 路网在国内同落在路口中心，"
                 "无 GCJ-02 偏移。")
    lines.append("- 复现：`python py/find_cross_junctions.py` → "
                 "`python py/render_cross_photos.py`。Overpass 原始响应缓存在 "
                 "`data/osm_cross_raw/`，瓦片缓存在 `data/tile_cache_cross/`。\n")
    lines.append("> 说明：这是**俯视航拍**，不是站在路口拍的 360° 街景。百度/腾讯街景均需商业密钥，"
                 "Mapillary 需 OAuth，Panoramax / KartaView 在中国大陆无覆盖，公开渠道取不到街景。"
                 "对 UAV 巡检而言俯视视角反而更贴合物理实际。\n")
    with io.open(os.path.join(OUT, "标准十字路口清单.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("-> 标准十字路口清单.md", flush=True)
    print("完成", flush=True)


if __name__ == "__main__":
    main()
