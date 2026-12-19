# -*- coding: utf-8 -*-
"""
build_scenes_cross.py —— 把「标准十字路口」点位导出成多路口仿真可直接读的场景文件
================================================================================

输出 data/scenes_cross.json，schema 与 data/scenes_osm.json 完全一致：
    {场景key: {label, city, latlon, cluster_size, radius_m, ring_gaps_m, source}}

这样 py/multi_scene.py --scenes scenes_cross.json 就能在不改动任何仿真代码逻辑的
前提下，把这批经过航拍目视复核的标准十字路口跑一遍 7 场景 × 5 档 η × 5 策略。

注意：本脚本只**新建** scenes_cross.json，绝不覆盖 scenes_osm.json。
原有 175 组仿真与 figures/multi/ 的结论因此完整保留，两套口径可并列对照。
"""
from __future__ import annotations

import io
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aop_sim as S          # noqa: E402
import age_route as AR       # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
SRC = os.path.join(DATA, "cross_junctions.json")
DST = os.path.join(DATA, "scenes_cross.json")

V_ROUTE = 15.0
T_H = 2.0


def build_one(key, sc):
    latlon = [tuple(map(float, p)) for p in sc["selected"]]
    poi = S.latlon_to_xy(latlon)
    N = len(poi)
    D = AR.dmat(poi)

    # 与 multi_scene.run_case 标定阈值时用的等权 TSP 环保持同一口径
    seq, _, _ = AR.route_search(poi, [1] * N, [1e9] * N,
                                V_ROUTE, T_H, seed=0, quick=True)
    gaps = [float(D[seq[i]][seq[(i + 1) % len(seq)]]) for i in range(len(seq))]

    xs = [p[0] for p in poi]
    ys = [p[1] for p in poi]
    cx, cy = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
    radius = max(math.hypot(p[0] - cx, p[1] - cy) for p in poi)

    names = sc.get("selected_names") or [[] for _ in latlon]
    return dict(
        label=sc["label"].replace("（OSM 实测）", "（标准十字路口）"),
        city=sc["city"],
        latlon=[list(p) for p in latlon],
        cluster_size=[1] * N,
        radius_m=round(radius, 1),
        ring_gaps_m=[round(g, 1) for g in gaps],
        road_names=[" / ".join(n) for n in names],
        source="OSM 路网拓扑判定 + Esri 航拍目视复核；"
               "取自 data/cross_junctions.json，导出 2026-11-04",
    )


def main():
    raw = json.load(io.open(SRC, encoding="utf-8"))
    out = {}
    for key, sc in raw.items():
        d = build_one(key, sc)
        out[key] = d
        print("%-10s N=%d 半径 %6.1f m  环间距 %s" %
              (key, len(d["latlon"]), d["radius_m"],
               "/".join("%.0f" % g for g in d["ring_gaps_m"])), flush=True)
    with io.open(DST, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("-> %s（未改动 scenes_osm.json）" % DST, flush=True)


if __name__ == "__main__":
    main()
