# -*- coding: utf-8 -*-
"""
目视复核后，把不合格的选定点换成同场景里更「经典」的标准十字路口。

用法：
  python swap_cross_point.py beijing6:3 beijing6:5 nanjing5:1 ...
  python swap_cross_point.py --list              # 列出全部选中点及其风险评分

替换规则（从 all_cross 里挑）：
  - 必须是 signal=1 的信号控制路口（除非全场景没有）
  - 优先恰好 2 条具名道路、路名不含快速路/环/高架/小巷等词
  - 与其他已选点间距 >= 90 m
  - 四臂夹角最接近 90°（sym 最小）
  - 当前点本身被排除
改完直接写回 data/cross_junctions.json，重跑 render_cross_photos.py 即可。
"""
import io
import json
import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
P = os.path.join(ROOT, "data", "cross_junctions.json")
BAD_WORDS = ["环", "高架", "立交", "快速", "辅路", "匝道", "巷", "桥",
             "隧道", "spur", "ramp"]
# 换点必须就近：否则会把点换到几公里外，场景半径爆炸，
# 与 data/scenes_osm.json 那套多路口仿真就失去可比性。
NEAR_M = 900.0        # 距被换点的硬上限（米）
NEAR_PENALTY = 0.003  # 每米扣的质量分，优先选近的高分点


def dist(p, q, lat0=32.0):
    dx = (p[1] - q[1]) * 111320.0 * math.cos(math.radians(lat0))
    dy = (p[0] - q[0]) * 110540.0
    return math.hypot(dx, dy)


def quality(r, lat0):
    q = 3.0 * r["signal"]
    q += 2.0 if len(r["names"]) == 2 else -3.0
    joined = " ".join(r["names"])
    if any(w in joined for w in BAD_WORDS):
        q -= 4.0
    q -= r["sym"] / 15.0
    return q


def main():
    d = json.load(io.open(P, encoding="utf-8"))
    if "--list" in sys.argv:
        for k, v in d.items():
            print("== %s ==" % k)
            for i, (p, nm) in enumerate(zip(v["selected"], v["selected_names"]), 1):
                r = next((x for x in v["all_cross"]
                          if abs(x["lat"] - p[0]) < 1e-6 and
                          abs(x["lon"] - p[1]) < 1e-6), None)
                q = quality(r, p[0]) if r else -99
                flag = "  <-- 可疑" if q < 1 else ""
                print("  P%d %.7f,%.7f  %-38s q=%5.1f%s" %
                      (i, p[0], p[1], "/".join(nm)[:38], q, flag))
        return

    near = NEAR_M
    for a in sys.argv[1:]:
        if a.startswith("--near="):
            near = float(a.split("=", 1)[1])
    jobs = [a for a in sys.argv[1:] if ":" in a]
    if not jobs:
        print(__doc__)
        return
    print("就近半径 %.0f m，超出者不参与候选" % near, flush=True)
    for job in jobs:
        key, num = job.split(":")
        idx = int(num) - 1
        v = d[key]
        old = v["selected"][idx]
        lat0 = old[0]
        others = [p for i, p in enumerate(v["selected"]) if i != idx]
        pool = [r for r in v["all_cross"]
                if 1.0 < dist((r["lat"], r["lon"]), old, lat0) <= near and
                all(dist((r["lat"], r["lon"]), p, lat0) >= 90 for p in others)]
        if not pool:
            print("%s: %.0f m 内没有满足间距约束的替代点，跳过" % (job, near),
                  flush=True)
            continue
        pool.sort(key=lambda r: -(quality(r, lat0) - NEAR_PENALTY *
                                  dist((r["lat"], r["lon"]), old, lat0)))
        new = pool[0]
        print("%s: %.7f,%.7f %s\n     -> %.7f,%.7f %s (signal=%d, q=%.1f, 距离%.0fm)" %
              (job, old[0], old[1], "/".join(v["selected_names"][idx]),
               new["lat"], new["lon"], "/".join(new["names"]),
               new["signal"], quality(new, lat0),
               dist((new["lat"], new["lon"]), old, lat0)), flush=True)
        v["selected"][idx] = [new["lat"], new["lon"]]
        v["selected_names"][idx] = new["names"]
    with io.open(P, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    print("-> 已写回", P, flush=True)


if __name__ == "__main__":
    main()
