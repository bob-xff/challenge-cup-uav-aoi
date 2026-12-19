"""
multi_scene.py —— 多场景（真实路口）+ 平均新鲜度优先 AGE 算法 vs 基线对照样例
===========================================================================

实验设计
--------
场景   : data/scenes_osm.json 里从 OSM 抓的 7 城市真实路口组（4/5/6 点）
权重   : A_max_i = k_i · T_eq，其中 T_eq 为等权 TSP 周期（固定，不随路线漂移）
         k_i = k0 · η^(u_i)，u_i∈[-1,1]，路口重要度权重 w_i ∝ 1/A_max_i（归一化）
         η=1.0 → 所有路口等权（主目标即系统等权 AAoI 最低）
         η>1.0 → 繁忙/高优先级路口权重更高（主目标即加权 W_AAoI 最低），峰值合规为次要参考

策略定位
--------
AGE   唯一核心算法：平均新鲜度优先的加权多访路线（见 age_route.py）
EQ    对比基线样例：等权最短 TSP 闭环（每点一圈恰好一次）
LAF   对比基线样例：最久未访问贪心
IDX   对比基线样例：一步前瞻索引贪心
MPC   对比基线样例：滚动时域策略

核心指标（第一目标在前，次要指标在后）
--------------------------------------
W_A_bar 加权平均 AoI (s，第一目标) ； A_bar 等权平均 AoI (s) ；
peak 峰值占用比 & V 越界次数 & feasible 是否守约（次要参考指标） ； E_bar / E_upd 能耗
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

import aop_sim as S
import age_route as AR

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SCENES = DATA / "scenes_osm.json"

ETAS = [1.0, 1.2, 1.4, 1.7, 2.0]
K0 = 1.50
V_ROUTE = 15.0
T_H = 2.0


def parse_args():
    """--scenes=<文件名> 换场景集；--tag=<后缀> 换输出名，默认行为完全不变。"""
    name, tag = SCENES.name, ""
    for a in sys.argv[1:]:
        if a.startswith("--scenes="):
            name = a.split("=", 1)[1]
        elif a.startswith("--tag="):
            tag = a.split("=", 1)[1]
    return name, tag


# ---------------------------------------------------------------------
# 场景装载
# ---------------------------------------------------------------------
def load_scenes(scene_file=None):
    path = DATA / (scene_file or SCENES.name)
    if not path.exists():
        raise SystemExit("缺少 %s，先跑 fetch_scenes.py / build_scenes_cross.py" % path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for key, d in raw.items():
        latlon = [tuple(p) for p in d["latlon"]]
        poi = S.latlon_to_xy(latlon)
        out.append(dict(key=key, label=d["label"], city=d["city"], poi=poi,
                        latlon=latlon, N=len(poi), ring_gaps=d.get("ring_gaps_m", []),
                        radius_m=d.get("radius_m", 0.0), source=d.get("source", "")))
    return out


def kmax(k: float, eta: float, u: np.ndarray):
    """k_i = k0 · η^u_i，u∈[-1,1]。η=1 时退化为均匀阈值。"""
    return k * np.power(eta, u)


# ---------------------------------------------------------------------
# 单个 (场景, η) 的完整实验
# ---------------------------------------------------------------------
def run_case(sc: dict, eta: float, u: np.ndarray, seed: int = 0, verbose=False):
    poi, N = sc["poi"], sc["N"]
    D = AR.dmat(poi)

    # ---- 基准周期：等权 TSP 闭环（每点一次）----
    seq_eq, _, _ = AR.route_search(poi, [1] * N, [1e9] * N, V_ROUTE, T_H, seed=seed, quick=True)
    T_eq = AR.ring_period(seq_eq, D, V_ROUTE, T_H)

    # ---- 参考阈值与重要度权重（归一化 w_i ∝ 1/A_max_i）----
    k = kmax(K0, eta, u)
    A_max = [float(ki * T_eq) for ki in k]
    weights = AR.derive_weights(N, A_max=A_max)

    # ---- 本方案唯一算法：平均新鲜度优先 AGE 多访路线 ----
    t0 = time.time()
    seq_age, n_age, info_age = AR.shortest_cycle(
        poi, A_max, V_ROUTE, T_H, seed=seed, quick=True, weights=weights
    )
    t_age = time.time() - t0
    T_age = AR.ring_period(seq_age, D, V_ROUTE, T_H)

    # ---- 对比基线样例：等权最短 TSP 闭环 ----
    seq_eq, _, _ = AR.route_search(poi, [1] * N, A_max, V_ROUTE, T_H, seed=seed, quick=True)
    T_eq2 = AR.ring_period(seq_eq, D, V_ROUTE, T_H)
    w_eq_analytic = AR.schedule(seq_eq, D, V_ROUTE, T_H, N, weights=weights)["W_AAoI"]
    aa_eq_analytic = AR.schedule(seq_eq, D, V_ROUTE, T_H, N)["AAoI"]

    rows = []

    def base_cfg(route, T_ref):
        return dict(poi=[tuple(p) for p in poi],
                    poi_name=["P%d" % (i + 1) for i in range(N)],
                    depot=tuple(poi[0]), N=N, A_max=list(A_max),
                    PRP_route=list(route), T_cycle=T_ref, route_len=0.0,
                    v_max=V_ROUTE, v_fixed=V_ROUTE,
                    v_grid=[8.0 + 0.5 * i for i in range(15)],
                    T_hover=T_H, ROTOR=dict(S.ROTOR),
                    T_sim=6000.0, T_warmup=1500.0,
                    mpc_safety=False, mpc_exact_K=True,
                    mpc_lambda=1e6, mpc_eps=1e-3)

    T_ref = min(T_eq2, T_age)

    for name, route, tag in (("AGE", seq_age, "age"), ("EQ", seq_eq, "eq")):
        c = base_cfg(route, T_ref)
        c["T_h"] = 3.5 * T_ref
        c["mpc_K"] = N
        r = S.run_simulation("PRP", c)
        w_a_bar = sum(weights[i] * r.A_bar_i[i] for i in range(N))
        rows.append(dict(scene=sc["key"], eta=eta, strategy=name, N=N,
                         T_cycle=(T_age if tag == "age" else T_eq2), T_ref=T_ref,
                         feasible_route=int(bool(info_age["feasible"]) if tag == "age" else 1),
                         route_len=AR.ring_period(route, D, 1.0, 0.0),
                         m=len(route), n_vec="|".join(map(str, ([1] * N if tag == "eq" else n_age))),
                         W_A_bar=w_a_bar, A_bar=r.A_bar, E_bar=r.E_bar,
                         V=r.V_cnt, V_all=r.V_cnt_total,
                         E_upd=r.E_per_update, peak=r.peak_ratio,
                         feasible=int(r.V_cnt == 0 and r.peak_ratio <= 1.0 + 1e-9),
                         visits="|".join(map(str, r.visits))))

    # ---- 对比基线样例：反应式策略（LAF / IDX / MPC）----
    for name in ("LAF", "IDX", "MPC"):
        c = base_cfg(seq_eq, T_ref)
        c["T_h"] = 3.5 * T_ref
        c["mpc_K"] = N
        r = S.run_simulation(name, c)
        w_a_bar = sum(weights[i] * r.A_bar_i[i] for i in range(N))
        rows.append(dict(scene=sc["key"], eta=eta, strategy=name, N=N,
                         T_cycle=T_ref, T_ref=T_ref, feasible_route=-1,
                         route_len=float("nan"), m=0, n_vec="",
                         W_A_bar=w_a_bar, A_bar=r.A_bar, E_bar=r.E_bar,
                         V=r.V_cnt, V_all=r.V_cnt_total,
                         E_upd=r.E_per_update, peak=r.peak_ratio,
                         feasible=int(r.V_cnt == 0 and r.peak_ratio <= 1.0 + 1e-9),
                         visits="|".join(map(str, r.visits))))

    if verbose:
        print("   %-10s η=%.1f W_AAoI: EQ=%.2f -> AGE=%.2f AAoI=%.2f n=%s (%.1fs)" %
              (sc["key"], eta, w_eq_analytic, info_age["W_AAoI"], info_age["AAoI"], n_age, t_age))

    extra = dict(scene=sc["key"], eta=eta, T_eq=T_eq, T_age=T_age,
                 n_age=list(n_age), m_age=len(seq_age), m_eq=N,
                 A_max=A_max, k=list(np.round(k, 4)), weights=[round(x, 6) for x in weights],
                 aa_age=info_age["AAoI"], w_aa_age=info_age["W_AAoI"],
                 aa_eq=aa_eq_analytic, w_aa_eq=w_eq_analytic,
                 feasible_age=int(info_age["feasible"]),
                 seq_age=[int(x) for x in seq_age], seq_eq=[int(x) for x in seq_eq],
                 poi=[[float(x), float(y)] for x, y in poi])
    return rows, extra


def main():
    scene_file, tag = parse_args()
    scenes = load_scenes(scene_file)
    stem = "multi_scene" + ("_" + tag if tag else "")
    print("场景集 %s -> 输出 %s.{csv,json}" % (scene_file, stem))
    print("载入 %d 个场景: %s" % (len(scenes), ", ".join(s["key"] for s in scenes)))

    all_rows, extras = [], []
    t0 = time.time()
    for si, sc in enumerate(scenes):
        if sc["N"] > 6:
            print("跳过 %s（N=%d 过大）" % (sc["key"], sc["N"]))
            continue
        rng = np.random.default_rng(1000 + si)
        # 强制铺满 [-1,1]：保证每个场景都有一个"最严"和一个"最松"的点，
        # 否则均匀采样常常取不到极值，η 再大也触发不了加权访问
        u = np.random.default_rng(1000 + si).permutation(np.linspace(-1.0, 1.0, sc["N"]))
        for eta in ETAS:
            print("[%d/%d] %s η=%.1f ..." % (si + 1, len(scenes), sc["key"], eta), flush=True)
            rows, extra = run_case(sc, eta, u, seed=si, verbose=True)
            all_rows += rows
            extras.append(extra)

    (DATA / (stem + ".json")).write_text(
        json.dumps(dict(rows=all_rows, cases=extras, etas=ETAS, k0=K0,
                        v_route=V_ROUTE, T_h=T_H, scenes_file=scene_file),
                   ensure_ascii=False, indent=1),
        encoding="utf-8")

    if all_rows:
        with open(DATA / (stem + ".csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            for r in all_rows:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    print("\n完成，%d 行，用时 %.1f s" % (len(all_rows), time.time() - t0))


if __name__ == "__main__":
    main()
