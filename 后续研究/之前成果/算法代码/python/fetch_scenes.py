"""
fetch_scenes.py —— 从 OpenStreetMap 抓取多个城市的真实信号交叉口，构造多场景样本

思路
----
1. 对每个城市给一个小 bbox（~2km × 2km，城市主干区）；
2. 抓 highway=traffic_signals 节点；
3. 一个十字路口在 OSM 里通常对应 3~6 个信号灯节点（每个转角一个），
   用并查集按 45 m 阈值聚成"路口簇"，取簇质心；
4. 从路口簇里选一组"紧凑且间距合理"的 N 点子集（贪心最小半径）；
5. 输出 data/scenes_osm.json，供 aop_sim 作为新预设加载。

依赖：标准库 + numpy（不引入 sklearn）。
"""

from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "scenes_osm.json"

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
]

# 城市 bbox: (south, west, north, east) —— 取各区核心商务/交通密集区
CITIES = [
    dict(key="foshan",  name="佛山禅城",   bbox=(23.0520, 113.1330, 23.0660, 113.1500), sizes=(4,)),
    dict(key="guangzhou", name="广州天河", bbox=(23.1250, 113.3150, 23.1400, 113.3350), sizes=(4, 6)),
    dict(key="shenzhen", name="深圳福田",  bbox=(22.5330, 114.0400, 22.5480, 114.0620), sizes=(4, 6)),
    dict(key="hangzhou", name="杭州西湖",  bbox=(30.2550, 120.1250, 30.2700, 120.1450), sizes=(4, 6)),
    dict(key="chengdu",  name="成都锦江",  bbox=(30.6300, 104.0700, 30.6450, 104.0900), sizes=(5,)),
    dict(key="beijing",  name="北京朝阳",  bbox=(39.9150, 116.4500, 39.9300, 116.4700), sizes=(6,)),
    dict(key="nanjing",  name="南京鼓楼",  bbox=(32.0500, 118.7700, 32.0650, 118.7900), sizes=(5,)),
    dict(key="tianjin",  name="天津和平",  bbox=(39.1150, 117.1900, 39.1300, 117.2100), sizes=(4,)),
]

R_EARTH = 6371000.0


def haversine(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    dla, dlo = la2 - la1, lo2 - lo1
    h = math.sin(dla / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dlo / 2) ** 2
    return 2 * R_EARTH * math.asin(math.sqrt(h))


def overpass(south, west, north, east, retries=2):
    q = ('[out:json][timeout:40];'
         'node["highway"="traffic_signals"](%f,%f,%f,%f);out body;' % (south, west, north, east))
    data = urllib.parse.urlencode({"data": q}).encode()
    last = None
    for attempt in range(retries):
        url = ENDPOINTS[attempt % len(ENDPOINTS)]
        req = urllib.request.Request(url, data=data,
                                     headers={"User-Agent": "uav-aoi-research/1.0 (academic simulation)"})
        try:
            with urllib.request.urlopen(req, timeout=75) as r:
                j = json.loads(r.read().decode())
            els = j.get("elements", [])
            if els:
                return els
            last = "empty"
        except Exception as ex:
            last = "%s: %s" % (type(ex).__name__, str(ex)[:60])
            time.sleep(2)
    print("    [warn] %s -> %s" % (CITIES_CTX, last))
    return []


# ---------------------------------------------------------------- 聚类
class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def cluster_nodes(pts, eps=45.0):
    """按 45 m 阈值把信号灯节点聚成交叉口，返回簇质心列表。"""
    n = len(pts)
    uf = UF(n)
    for i in range(n):
        for j in range(i + 1, n):
            if haversine(pts[i], pts[j]) <= eps:
                uf.union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)
    cents = []
    for idxs in groups.values():
        arr = np.array([pts[i] for i in idxs])
        cents.append((float(arr[:, 0].mean()), float(arr[:, 1].mean()), len(idxs)))
    return cents


def pick_compact(cents, k, rmin=120.0, rmax=1100.0):
    """
    选 k 个路口组成"紧凑片区"：
    对每个候选中心，取最近 k-1 个点，得最大半径 R；
    在 R∈[rmin, rmax] 的候选里取 R 最小者（太近则缺乏路网意义）。
    """
    if len(cents) < k:
        return None
    P = [(c[0], c[1]) for c in cents]
    n = len(P)
    D = [[haversine(P[i], P[j]) for j in range(n)] for i in range(n)]
    best = None
    for i in range(n):
        order = sorted(range(n), key=lambda j: D[i][j])[:k]
        R = max(D[i][j] for j in order)
        if R < rmin or R > rmax:
            continue
        tot = sum(D[order[a]][order[b]] for a in range(k) for b in range(a + 1, k))
        score = tot
        if best is None or score < best[0]:
            best = (score, order, R)
    if best is None:
        return None
    return best[1], best[2], P


CITIES_CTX = ""


def main():
    global CITIES_CTX
    out = {}
    for city in CITIES:
        CITIES_CTX = city["name"]
        s, w, n, e = city["bbox"]
        print("== %s (%s) ==" % (city["name"], city["key"]), flush=True)
        t0 = time.time()
        els = overpass(s, w, n, e)
        pts = [(x["lat"], x["lon"]) for x in els]
        print("   信号灯节点 %d 个，%.1fs" % (len(pts), time.time() - t0), flush=True)
        if len(pts) < 8:
            print("   节点过少，跳过")
            continue
        cents = cluster_nodes(pts)
        print("   聚成路口簇 %d 个" % len(cents))
        for k in city["sizes"]:
            got = pick_compact(cents, k)
            if got is None:
                print("   选 %d 点失败（簇不足或间距不合）" % k)
                continue
            order, R, P = got
            poi = [P[i] for i in order]
            # 间距矩阵（米）
            gaps = [round(haversine(poi[i], poi[(i + 1) % k]), 1) for i in range(k)]
            key = "%s%d" % (city["key"], k)
            out[key] = dict(
                label="%s · %d 路口（OSM 实测）" % (city["name"], k),
                city=city["name"],
                latlon=[[round(p[0], 7), round(p[1], 7)] for p in poi],
                cluster_size=[int(cents[i][2]) for i in order],
                radius_m=round(R, 1),
                ring_gaps_m=gaps,
                source="OpenStreetMap highway=traffic_signals, bbox=%s, 抓取 %s" % (
                    str(city["bbox"]), time.strftime("%Y-%m-%d")),
            )
            print("   ✓ %-14s R=%.0fm 环间距=%s" % (key, R, gaps))
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n写出 %s（%d 个场景）" % (OUT, len(out)))


if __name__ == "__main__":
    main()
