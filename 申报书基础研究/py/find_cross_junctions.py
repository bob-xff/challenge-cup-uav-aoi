# -*- coding: utf-8 -*-
"""
从 OSM 路网里筛出「经典标准十字路口」并重新组成巡检场景。

判定标准（拓扑 + 几何，不依赖 traffic_signals 节点的标注位置）：
  找到被 >=2 条**不同名称**的具名道路共享的节点，取每条道路在该节点
  两侧各延伸 ~40 m 的出射方向。合格需同时满足：
    1. 出射方向聚成恰好 4 条臂（排除 T 型、L 型、五路及畸形多路）
    2. 排序后 φ3-φ1 ≈ 180°、φ4-φ2 ≈ 180°（两两对径）
    3. 相邻臂夹角 ∈ [65°, 115°]（正交容差）
    4. 中心附近无 junction=roundabout / bridge / layer≠0（排除环岛、立交）
    5. 至少 2 个不同道路名（排除同一条路的折弯被误判成十字）
  40 m 内有 traffic_signals 节点的记为「信号控制十字」，选点时优先。

输出 data/cross_junctions.json；原始 Overpass 响应缓存到 data/osm_cross_raw/。
"""
import io
import json
import math
import os
import re
import sys
import time
import urllib.parse
import urllib.request

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCENES = json.load(io.open(os.path.join(ROOT, "data", "scenes_osm.json"),
                           encoding="utf-8"))
RAW = os.path.join(ROOT, "data", "osm_cross_raw")
os.makedirs(RAW, exist_ok=True)
OUT = os.path.join(ROOT, "data", "cross_junctions.json")

UA = {"User-Agent": "uav-aoi-research/1.0 (academic, non-commercial)"}
ENDPOINT = "https://overpass-api.de/api/interpreter"

HW = ("motorway|trunk|primary|secondary|tertiary|residential|unclassified|"
      "living_street|pedestrian")
QUERY = """[out:json][timeout:120];
(
  node["highway"="traffic_signals"]({s},{w},{n},{e});
  way["highway"~"^({hw})$"]({s},{w},{n},{e});
);
out geom;
"""

ANG_MIN, ANG_MAX = 65.0, 115.0
PAIR_TOL = 28.0              # 对径容差 (度)
ARM_MERGE = 32.0             # 方向聚类容差 (度)
BBOX_GROW = 1.5


# --------------------------------------------------------------- Overpass
def bbox_of(src, grow=BBOX_GROW):
    m = re.search(r"bbox=\(([^)]+)\)", src)
    s, w, n, e = [float(x) for x in m.group(1).split(",")]
    clat, clon = (s + n) / 2, (w + e) / 2
    h, v = (n - s) / 2 * grow, (e - w) / 2 * grow
    return (clat - h, clon - v, clat + h, clon + v)


def overpass(bb, key):
    cache = os.path.join(RAW, key + ".json")
    if os.path.exists(cache) and os.path.getsize(cache) > 2000:
        print("  %s: 用缓存" % key, flush=True)
        return json.load(io.open(cache, encoding="utf-8"))
    s, w, n, e = bb
    q = QUERY.format(s=s, w=w, n=n, e=e, hw=HW)
    data = urllib.parse.urlencode({"data": q}).encode()
    last = None
    for attempt in range(8):
        # 每次重试前重新查缓存：允许外部预取脚本把数据放进来
        if os.path.exists(cache) and os.path.getsize(cache) > 2000:
            print("  %s: 检测到外部缓存，直接用" % key, flush=True)
            return json.load(io.open(cache, encoding="utf-8"))
        try:
            req = urllib.request.Request(ENDPOINT, data=data, headers=UA)
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=150) as r:
                j = json.loads(r.read().decode("utf-8"))
            print("  %s: OK %d 元素, %.0fs" % (key, len(j.get("elements", [])),
                                              time.time() - t0), flush=True)
            with io.open(cache, "w", encoding="utf-8") as f:
                json.dump(j, f, ensure_ascii=False)
            return j
        except Exception as ex:
            last = ex
            print("  %s: 第 %d 次失败 %s" % (key, attempt + 1,
                                            str(ex)[:90]), flush=True)
            time.sleep(min(4 * (attempt + 1), 20))
    raise RuntimeError("%s Overpass 全部失败: %s" % (key, last))


# --------------------------------------------------------------- 几何工具
def local_xy(lat, lon, lat0, lon0):
    return ((lon - lon0) * 111320.0 * math.cos(math.radians(lat0)),
            (lat - lat0) * 110540.0)


def back_ll(x, y, lat0, lon0):
    return (lat0 + y / 110540.0,
            lon0 + x / (111320.0 * math.cos(math.radians(lat0))))


def dist_m(p, q, lat0):
    dx = (p[1] - q[1]) * 111320.0 * math.cos(math.radians(lat0))
    dy = (p[0] - q[0]) * 110540.0
    return math.hypot(dx, dy)


# --------------------------------------------------------------- 拓扑判定
def build_index(j, lat0, lon0):
    """共享节点索引: (lat7,lon7) -> [(way_idx, pos)], 以及信号灯点 xy 列表。"""
    ways, signals, idx = [], [], {}
    for el in j.get("elements", []):
        if el["type"] == "node":
            signals.append(local_xy(el["lat"], el["lon"], lat0, lon0))
        elif el["type"] == "way" and "geometry" in el:
            g = el["geometry"]
            if len(g) < 2:
                continue
            wi = len(ways)
            ways.append((g, el.get("tags", {})))
            for pos, pt in enumerate(g):
                key = (round(pt["lat"], 7), round(pt["lon"], 7))
                idx.setdefault(key, []).append((wi, pos))
    return ways, signals, idx


def out_directions(g, pos, lat0, lon0, reach=42.0):
    """每条道路在该节点两侧各延伸 reach 米，返回出射方向角列表。"""
    c = local_xy(g[pos]["lat"], g[pos]["lon"], lat0, lon0)
    out = []
    for step in (-1, 1):
        acc, prev, p = 0.0, c, pos
        while 0 <= p + step < len(g) and acc < reach:
            p += step
            q = local_xy(g[p]["lat"], g[p]["lon"], lat0, lon0)
            acc += math.hypot(q[0] - prev[0], q[1] - prev[1])
            prev = q
        if acc >= 12.0:
            out.append(math.degrees(math.atan2(prev[1] - c[1],
                                               prev[0] - c[0])) % 360.0)
    return out


def cluster_dirs(dirs):
    """环形聚类（容差 ARM_MERGE），返回各臂中心角。"""
    if not dirs:
        return []
    ds = sorted(dirs)
    groups, cur = [], [ds[0]]
    for d in ds[1:]:
        if d - cur[-1] <= ARM_MERGE:
            cur.append(d)
        else:
            groups.append(cur)
            cur = [d]
    groups.append(cur)
    if len(groups) > 1 and (groups[0][0] + 360 - groups[-1][-1]) <= ARM_MERGE:
        groups[0] = [x - 360 for x in groups[-1]] + groups[0]
        groups.pop()
    centers = []
    for g in groups:
        z = sum(complex(math.cos(math.radians(a)), math.sin(math.radians(a)))
                for a in g) / len(g)
        centers.append(math.degrees(math.atan2(z.imag, z.real)) % 360.0)
    return sorted(centers)


def evaluate(key, ways, idx, signals, lat0, lon0):
    """返回该共享节点是否为标准十字，及路名等元信息。"""
    refs = idx[key]
    if len(refs) < 2:
        return None
    names, dirs = set(), []
    for wi, pos in refs:
        g, tags = ways[wi]
        if tags.get("junction") == "roundabout" or tags.get("bridge") or \
           tags.get("layer") not in (None, "0", 0):
            return None
        if tags.get("name"):
            names.add(tags["name"])
        dirs.extend(out_directions(g, pos, lat0, lon0))
    if len(names) < 2:
        return None
    arms = cluster_dirs(dirs)
    if len(arms) != 4:
        return None
    gaps = [(arms[(i + 1) % 4] - arms[i]) % 360 for i in range(4)]
    if abs(gaps[0] + gaps[1] - 180) > PAIR_TOL or \
       abs(gaps[2] + gaps[3] - 180) > PAIR_TOL:
        return None
    if not all(ANG_MIN <= g <= ANG_MAX for g in gaps):
        return None
    cx, cy = local_xy(key[0], key[1], lat0, lon0)
    has_sig = any(math.hypot(sx - cx, sy - cy) < 45 for sx, sy in signals)
    sym = sum(abs(g - 90.0) for g in gaps)
    la, lo = back_ll(cx, cy, lat0, lon0)
    return dict(lat=round(la, 7), lon=round(lo, 7),
                names=sorted(names), angles=[round(a, 1) for a in arms],
                gaps=[round(g, 1) for g in gaps],
                sym=round(sym, 2), signal=int(has_sig))


# --------------------------------------------------------------- 场景挑选
def ring_len(pts, lat0):
    import itertools
    n = len(pts)
    best = float("inf")
    for perm in itertools.permutations(range(1, n)):
        order = (0,) + perm
        L = sum(dist_m(pts[order[i]], pts[order[(i + 1) % n]], lat0)
                for i in range(n))
        best = min(best, L)
    return best


def pick(pts, n, lat0, rng, tries=1200):
    if len(pts) < n:
        return None
    # 信号控制十字优先参与抽样
    pool = np.array([i for i in range(len(pts))])
    w = np.array([1.0 + 2.0 * pts[i]["signal"] for i in pool])
    w /= w.sum()
    best, best_s = None, float("inf")
    for _ in range(tries):
        idx = rng.choice(pool, size=n, replace=False, p=w)
        sel = [pts[i] for i in idx]
        d = [dist_m((sel[i]["lat"], sel[i]["lon"]),
                    (sel[j]["lat"], sel[j]["lon"]), lat0)
             for i in range(n) for j in range(i + 1, n)]
        if min(d) < 90:
            continue
        s = ring_len([(p["lat"], p["lon"]) for p in sel], lat0)
        s -= 25.0 * sum(p["signal"] for p in sel)     # 偏好信号灯路口
        if s < best_s:
            best_s, best = s, sel
    return best


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    path = OUT if not only else OUT.replace(".json", "_%s.json" % only)
    rng = np.random.default_rng(20261104)
    result = {}
    # 断点续跑：已有且成功的场景直接跳过
    if not only and os.path.exists(path):
        try:
            result = json.load(io.open(path, encoding="utf-8"))
        except Exception:
            result = {}
    # 并发预取所有缺失的 Overpass 缓存（2 并发，避免官方端点限流过重）
    if not only:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        missing = [k for k in SCENES
                   if not (os.path.exists(os.path.join(RAW, k + ".json")) and
                           os.path.getsize(os.path.join(RAW, k + ".json")) > 2000)]
        if missing:
            print("并发预取 %d 个城市的路网: %s" % (len(missing), missing),
                  flush=True)

            def _job(k):
                try:
                    overpass(bbox_of(SCENES[k]["source"]), k)
                    return k, "OK"
                except Exception as e:
                    return k, "FAIL " + str(e)[:80]

            with ThreadPoolExecutor(max_workers=2) as ex:
                for fut in as_completed([ex.submit(_job, k) for k in missing]):
                    k, s = fut.result()
                    print("  预取 %s: %s" % (k, s), flush=True)

    for key, sc in SCENES.items():
        if only and key != only:
            continue
        if not only and result.get(key, {}).get("selected"):
            print("== %s: 已完成，跳过 ==" % key, flush=True)
            continue
        bb = bbox_of(sc["source"])
        print("== %s  bbox=%s ==" % (key, tuple(round(v, 4) for v in bb)),
              flush=True)
        j = overpass(bb, key)
        lat0, lon0 = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
        ways, signals, idx = build_index(j, lat0, lon0)
        print("   道路 %d 条，信号灯节点 %d 个，共享节点 %d 个" %
              (len(ways), len(signals), len(idx)), flush=True)

        found = []
        for pt in idx:
            r = evaluate(pt, ways, idx, signals, lat0, lon0)
            if r:
                found.append(r)
        found.sort(key=lambda r: (-r["signal"], r["sym"]))
        kept = []
        for r in found:
            if all(dist_m((r["lat"], r["lon"]), (k["lat"], k["lon"]), lat0) > 45
                   for k in kept):
                kept.append(r)
        print("   合格标准十字 %d 个（其中信号控制 %d 个）" %
              (len(kept), sum(r["signal"] for r in kept)), flush=True)
        for r in kept[:6]:
            print("      %.7f,%.7f  夹角%s  %s" %
                  (r["lat"], r["lon"], r["gaps"], "/".join(r["names"])[:40]),
                  flush=True)

        n = len(sc["latlon"])
        sel = pick(kept, n, lat0, rng)
        if sel is None:
            print("   !! 合格点不足 %d 个，需扩大 bbox" % n, flush=True)
        result[key] = dict(label=sc["label"], city=sc["city"],
                           all_cross=kept,
                           selected=[[r["lat"], r["lon"]] for r in sel] if sel else [],
                           selected_names=[r["names"] for r in sel] if sel else [])
        # 每个场景完成即落盘，中途失败不丢已完成的城市
        with io.open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
        print("   -> 已落盘（%d/%d 场景）" % (len(result), len(SCENES)), flush=True)
    print("-> %s" % path, flush=True)


if __name__ == "__main__":
    main()
