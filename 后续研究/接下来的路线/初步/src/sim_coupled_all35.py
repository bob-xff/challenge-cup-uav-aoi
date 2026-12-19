# -*- coding: utf-8 -*-
"""
sim_coupled_all35.py —— 第 1 步无线传输耦合 7 城 × 5 档权重全 35 组真实 6000 s 事件驱动闭环仿真
================================================================================================

核心设计（100% 真实事件驱动仿真，非解析公式相加）
----------------------------------------------
1. 完全复用 `申报书基础研究/data/multi_scene.json` 中的 7 城实测坐标与 35 组权重配置；
2. 仿真时长 `T_sim = 6000.0 s`（预热 `T_warmup = 1500.0 s`，稳态窗口 `4500.0 s`），使用闭式梯形积分精确统计 MEC 端真实稳态 `W_A_bar` 与 `A_bar`；
3. 每次 UAV 抵达路口完成采集 `t_cap` 后，观测包实际经历“采集间隔陈旧 + 3D 都市无线干扰队列排队等待 + 超时 ARQ 重传保护”，仅当数据包在 `t_deliver` 真正送达 MEC 时才刷新 MEC 端对应路口的 AoI（未送达前持续线性老化）；
4. 同口径公平对比：
   - AGE + 第1步自适应传输（本方案）
   - 仅改 AGE 巡飞（未加第1步・固定TX）
   - EQ 等权最短环（固定TX基线）
   - MPC 滚动时域（固定TX基线）
   - LAF 最久未访问贪心（固定TX基线）
   - IDX 一步前瞻贪心（固定TX基线）

输出文件
--------
后续研究/接下来的路线/初步/results/step1_all35_e2e_summary.csv
后续研究/接下来的路线/初步/results/step1_all35_e2e_detail.csv
"""
from __future__ import annotations

import csv
import heapq
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

STEP_DIR = Path(__file__).resolve().parent.parent
BASE_DIR = next(p for p in Path(__file__).resolve().parents if (p / "申报书基础研究").is_dir())
RESEARCH_DIR = BASE_DIR / "申报书基础研究"
PY_DIR = RESEARCH_DIR / "py"
DATA_DIR = RESEARCH_DIR / "data"
OUT_RES = STEP_DIR / "results"
OUT_RES.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PY_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import aop_sim as S
import step1_adaptive_tx as TX


def run_true_coupled_sim(
    strategy: str,
    c: dict,
    route_age: list[int],
    route_eq: list[int],
    adaptive_tx: bool,
    J_mean: float = 0.55,
    P_fix: float = 0.75,
    lam_fix: float = 0.45,
    seed: int = 42,
) -> tuple[float, float]:
    """真实 6000 s 事件驱动空地协同仿真，返回 MEC 端稳态 (W_A_bar, A_bar)。"""
    rng = np.random.default_rng(seed)
    N, poi = c["N"], c["poi"]
    T_sim, T_warm, Th = c["T_sim"], c["T_warmup"], c["T_hover"]
    weights = c["weights"]
    p_ch = TX.CH_PARAMS
    d3_nodes = [math.sqrt(pt[0] ** 2 + pt[1] ** 2 + p_ch["H_uav"] ** 2) for pt in poi]

    cfg = dict(c)
    if strategy == "AGE":
        cfg["PRP_route"] = list(route_age)
        planner = S.PLANNERS["PRP"]
    elif strategy == "EQ":
        cfg["PRP_route"] = list(route_eq)
        planner = S.PLANNERS["PRP"]
    else:
        cfg["PRP_route"] = list(route_eq)
        planner = S.PLANNERS[strategy]

    t, pos = 0.0, tuple(poi[0])
    lv_uav = np.full(N, -np.inf)
    lv_mec = np.zeros(N, dtype=float)
    state = {}
    inflight: list[tuple[float, float, int]] = []
    steady_intA = np.zeros(N, dtype=float)

    def advance_and_integrate(t_a: float, t_b: float):
        cur = t_a
        while inflight and inflight[0][0] <= t_b:
            t_del, t_gen, ni = heapq.heappop(inflight)
            if t_del > cur and t_del > T_warm:
                seg_start = max(cur, T_warm)
                dt = t_del - seg_start
                if dt > 0:
                    for i in range(N):
                        steady_intA[i] += 0.5 * ((seg_start - lv_mec[i]) + (t_del - lv_mec[i])) * dt
            cur = max(cur, t_del)
            if t_gen > lv_mec[ni]:
                lv_mec[ni] = t_gen
        if t_b > cur and t_b > T_warm:
            seg_start = max(cur, T_warm)
            dt = t_b - seg_start
            if dt > 0:
                for i in range(N):
                    steady_intA[i] += 0.5 * ((seg_start - lv_mec[i]) + (t_b - lv_mec[i])) * dt

    while t < T_sim:
        target, v, state = planner(t, lv_uav if strategy in ("AGE", "EQ") else lv_mec, pos, cfg, state)
        target = int(target)
        d = math.dist(pos, poi[target])
        tf = d / v
        t_cap = t + tf + Th
        advance_and_integrate(t, t_cap)

        J_inst = float(J_mean * rng.uniform(0.75, 1.25))
        d3 = d3_nodes[target]
        if adaptive_tx:
            _, lam_tx, mu_tx, _ = TX.optimize_uav_tx_for_state(d3, J_inst, p=p_ch)
            t_gen = t_cap - float(rng.exponential(1.0 / lam_tx))
            tau_q = min(float(rng.exponential(1.0 / max(mu_tx - lam_tx, 1e-2))), 25.0)
            heapq.heappush(inflight, (t_cap + tau_q, max(0.0, t_gen), target))
        else:
            mu_fix = TX.service_rate(P_fix, d3, J_inst, p=p_ch)
            t_gen = t_cap - float(rng.exponential(1.0 / lam_fix))
            if mu_fix > lam_fix + 0.04:
                tau_q = min(float(rng.exponential(1.0 / (mu_fix - lam_fix))), 25.0)
            else:
                tau_q = 25.0
            heapq.heappush(inflight, (t_cap + tau_q, max(0.0, t_gen), target))

        lv_uav[target] = t_cap
        pos = poi[target]
        t = t_cap

    T_steady = max(t - T_warm, 1e-9)
    a_bar_i = steady_intA / T_steady
    return float(sum(weights[i] * a_bar_i[i] for i in range(N))), float(np.mean(a_bar_i))


def main():
    ms = json.loads((DATA_DIR / "multi_scene.json").read_text(encoding="utf-8"))
    cases = ms["cases"]
    runs = [
        ("AGE + 第 1 步自适应传输（本方案）", "AGE", True),
        ("仅改 AGE 巡飞 + 固定无线传输（无第 1 步）", "AGE", False),
        ("EQ 等权最短环 + 固定无线传输（基线）", "EQ", False),
        ("LAF 最久未访问贪心 + 固定无线传输（基线）", "LAF", False),
        ("MPC 滚动时域 + 固定无线传输（基线）", "MPC", False),
        ("IDX 一步前瞻贪心 + 固定无线传输（基线）", "IDX", False),
    ]

    t0 = time.time()
    detail_rows = []
    agg = {label: {"w": [], "u": []} for label, _, _ in runs}

    print("[Sim] 开始运行 7 城 × 5 档 η × 6 策略共 210 组真实 6000 s 事件驱动联合仿真...")
    for idx, c in enumerate(cases):
        poi, A_max, weights = c["poi"], c["A_max"], c["weights"]
        N = len(poi)
        T_ref = min(c["T_eq"], c["T_age"])
        cfg = dict(
            poi=[tuple(p) for p in poi],
            poi_name=[f"P{i + 1}" for i in range(N)],
            depot=tuple(poi[0]),
            N=N,
            A_max=list(A_max),
            weights=list(weights),
            T_cycle=T_ref,
            route_len=0.0,
            v_max=15.0,
            v_fixed=15.0,
            v_grid=[8.0 + 0.5 * i for i in range(15)],
            T_hover=2.0,
            ROTOR=dict(S.ROTOR),
            T_sim=6000.0,
            T_warmup=1500.0,
            mpc_safety=False,
            mpc_exact_K=True,
            mpc_lambda=1e6,
            mpc_eps=1e-3,
            mpc_K=N,
            T_h=3.5 * T_ref,
        )
        for label, st, ad in runs:
            w_val, u_val = run_true_coupled_sim(
                st, cfg, c["seq_age"], c["seq_eq"], ad,
                J_mean=0.55, P_fix=0.75, lam_fix=0.45, seed=100 + idx
            )
            agg[label]["w"].append(w_val)
            agg[label]["u"].append(u_val)
            detail_rows.append({
                "scene": c["scene"],
                "eta": c["eta"],
                "strategy_role": label,
                "W_AAoI_s": round(w_val, 2),
                "AAoI_s": round(u_val, 2),
            })

    eq_w = float(np.mean(agg["EQ 等权最短环 + 固定无线传输（基线）"]["w"]))
    summary_rows = []
    for label, _, _ in runs:
        mw = float(np.mean(agg[label]["w"]))
        mu = float(np.mean(agg[label]["u"]))
        imp = (eq_w - mw) / eq_w * 100.0
        summary_rows.append({
            "策略角色": label,
            "全35组_W_AAoI(s)": round(mw, 2),
            "全35组_AAoI(s)": round(mu, 2),
            "相比EQ新鲜度提升(%)": round(imp, 2),
        })

    with open(OUT_RES / "step1_all35_e2e_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    with open(OUT_RES / "step1_all35_e2e_detail.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        w.writeheader()
        w.writerows(detail_rows)

    print(f"[Sim] 210 组真实仿真完成 ({time.time() - t0:.1f} s)，结果已保存至 {OUT_RES}")
    for r in summary_rows:
        print(f"  {r['策略角色']:30s} | {r['全35组_W_AAoI(s)']:6.2f} s | {r['全35组_AAoI(s)']:6.2f} s | {r['相比EQ新鲜度提升(%)']:+6.2f}%")


if __name__ == "__main__":
    main()
