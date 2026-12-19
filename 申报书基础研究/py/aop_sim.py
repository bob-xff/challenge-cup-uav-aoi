"""
aop_sim.py  —— 无人机无限持续巡检（峰值 AoI 约束）仿真内核
================================================================
Python 参考实现。与 MATLAB 版 run_simulation.m / planner_*.m 逐行对应，
用于在本机（无 MATLAB）产生可复现的数据、图表与演示。

设计原则
--------
1. 事件驱动：时间只向前，无 episode 重置；只有"拍摄完成"才刷新对应路口。
2. 稳态指标用事件段闭式梯形积分（AoI 段内严格线性 => 精确值，无离散化误差）。
3. 越界只统计 t > T_warmup 的稳态段（与"稳态"口径一致）。
4. 能耗模型：Zeng / R1 闭式旋翼功耗 P(v)；悬停取 P(0) = P0 + Pi。

作者说明
--------
本文件是"权威数据源"。MATLAB 版由于本机无 MATLAB 无法实跑，
以本文件跑出的数字做交叉校验（见 py/validate_report.json）。
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

# =====================================================================
# 1. 场景预设
# =====================================================================
# grid4 : 经典四路口城市路网（2x2 网格，对齐 R2 "UAV grid patrol" 设定）
# corridor6 : 原始交付包中的 6 路口弯曲公路（保留以做规模对照）
PRESETS = {
    "grid4": {
        "label": "经典四路口路网（2×2 网格）",
        "poi": [(0.0, 0.0), (400.0, 0.0), (400.0, 300.0), (0.0, 300.0)],
        "poi_name": ["路口1(西南)", "路口2(东南)", "路口3(东北)", "路口4(西北)"],
        "depot": (200.0, 150.0),          # 机巢位于街区中心
        "A_max_k": [1.10, 1.25, 1.60, 1.15],   # A_max_i = k_i * T_cycle
    },
    "real4": {
        "label": "真实四路口（佛山禅桂 · OSM 实测坐标）",
        # WGS84 经纬度，按 西南→东南→东北→西北 排列
        "latlon": [(23.0578939, 113.1402287),   # 1 西南
                   (23.0577777, 113.1432906),   # 2 东南
                   (23.0604951, 113.1434124),   # 3 东北
                   (23.0606147, 113.1403463)],  # 4 西北
        "poi_name": ["路口1(西南)", "路口2(东南)", "路口3(东北)", "路口4(西北)"],
        "A_max_k": [1.10, 1.25, 1.60, 1.15],
        "source": "OpenStreetMap highway=traffic_signals, 抓取于 2026-10-31；"
                  "节点 12211188110 / 12960149136 / 12960149139 等（每角 4 个信号灯节点取簇中心）",
    },
    "corridor6": {
        "label": "六路口弯曲公路（原始场景）",
        "poi": [(100, 60), (250, 180), (400, 100), (550, 240), (700, 160), (850, 300)],
        "poi_name": ["路口1", "路口2", "路口3", "路口4", "路口5", "路口6"],
        "depot": (0.0, 0.0),
        "A_max_k": [1.10, 1.25, 1.45, 1.15, 1.30, 1.60],
    },
}

# =====================================================================
# 2b. 经纬度 -> 局部切平面（米）
# =====================================================================
R_EARTH = 6371000.0


def latlon_to_xy(latlon, origin=None):
    """
    WGS84 经纬度 -> 以 origin 为原点的局部切平面米制坐标。

    球面近似：dy = R·Δφ，dx = R·cos(φ0)·Δλ。
    研究尺度 < 1 km，与椭球/Haversine 的差异 < 0.5 m，对 T_cycle 的影响 < 0.01 s。
    origin 缺省取四点质心。
    """
    arr = np.asarray(latlon, dtype=float)
    if origin is None:
        origin = (float(arr[:, 0].mean()), float(arr[:, 1].mean()))
    lat0 = math.radians(origin[0])
    dy = R_EARTH * np.radians(arr[:, 0] - origin[0])
    dx = R_EARTH * math.cos(lat0) * np.radians(arr[:, 1] - origin[1])
    return [(float(x), float(y)) for x, y in zip(dx, dy)]


# 旋翼参数（R1 高思华 / Zeng 闭式模型）
ROTOR = dict(P0=79.86, Pi=88.63, Utip=120.0, v0=4.03, d0=0.3, rho=1.225, s=0.05, A=0.503)


# =====================================================================
# 2. 物理模型
# =====================================================================
def p_rotor(v: float, c: dict) -> float:
    """旋翼无人机平飞/悬停瞬时推进功耗 (W)。v=0 即悬停。"""
    p = c["ROTOR"]
    P0, Pi, Utip, v0 = p["P0"], p["Pi"], p["Utip"], p["v0"]
    d0, rho, s, A = p["d0"], p["rho"], p["s"], p["A"]
    return (
        P0 * (1.0 + 3.0 * v ** 2 / Utip ** 2)
        + Pi * math.sqrt(math.sqrt(1.0 + v ** 4 / (4.0 * v0 ** 4)) - v ** 2 / (2.0 * v0 ** 2))
        + 0.5 * d0 * rho * s * A * v ** 3
    )


def cruise_energy(d: float, v: float, c: dict) -> float:
    """两点间巡航能耗 (J) = P(v) * d/v。"""
    if v <= 0:
        raise ValueError("飞行速度必须 > 0")
    return p_rotor(v, c) * d / v


# =====================================================================
# 3. 路线与配置
# =====================================================================
def tsp_route(poi) -> list[int]:
    """最短 TSP 闭环路线（N<=8 穷举，否则最近邻）。返回 0-based 索引序列。"""
    n = len(poi)
    D = np.array([[math.dist(a, b) for b in poi] for a in poi])
    if n <= 8:
        best_len, best_r = float("inf"), list(range(n))
        for perm in itertools.permutations(range(n)):
            L = sum(D[perm[k], perm[k + 1]] for k in range(n - 1)) + D[perm[-1], perm[0]]
            if L < best_len:
                best_len, best_r = L, list(perm)
        return best_r
    route, unvisited = [0], list(range(1, n))
    while unvisited:
        cur = route[-1]
        nxt = min(unvisited, key=lambda j: D[cur, j])
        route.append(nxt)
        unvisited.remove(nxt)
    return route


def route_period(route, poi, c: dict) -> float:
    """周期路线单圈时长 (s)。"""
    n = len(route)
    return sum(math.dist(poi[route[k]], poi[route[(k + 1) % n]]) / c["v_fixed"] for k in range(n)) \
        + n * c["T_hover"]


def route_length(route, poi) -> float:
    n = len(route)
    return sum(math.dist(poi[route[k]], poi[route[(k + 1) % n]]) for k in range(n))


def load_config(preset: str = "grid4", **overrides) -> dict:
    """构造完整配置。A_max 由 k_i * T_cycle 派生（可被 overrides 覆盖）。"""
    P = PRESETS[preset]
    if "latlon" in P:                      # 真实坐标场景：经纬度 -> 以机巢为原点的米制
        latlon = [tuple(map(float, p)) for p in P["latlon"]]
        origin = P.get("depot_latlon") or (
            sum(p[0] for p in latlon) / len(latlon), sum(p[1] for p in latlon) / len(latlon))
        poi_xy, depot_xy = latlon_to_xy(latlon, origin), (0.0, 0.0)
    else:
        latlon, origin = None, None
        poi_xy = [tuple(map(float, p)) for p in P["poi"]]
        depot_xy = tuple(map(float, P["depot"]))
    c = dict(
        preset=preset,
        label=P["label"],
        poi=poi_xy,
        poi_name=list(P["poi_name"]),
        depot=depot_xy,
        latlon=latlon,
        origin=origin,
        source=P.get("source", ""),
        A_max_k=list(P["A_max_k"]),
        v_max=15.0,          # 最大飞行速度 (m/s)
        v_fixed=15.0,        # 基线固定巡航速度 (m/s)
        v_grid=[8.0 + 0.5 * i for i in range(15)],   # MPC 可选航速档位 8~15 m/s
        T_hover=2.0,         # 单次拍摄悬停 (s)
        ROTOR=dict(ROTOR),
        T_sim=8000.0,
        T_warmup=2000.0,
        mpc_safety=False,    # True=额外要求"任何时刻保留一次救援余量"（更保守，紧约束下可能不可行）
        mpc_exact_K=True,    # True=只枚举满长度 K_max 步（保证候选序列可比）
        mpc_lambda=1e6,
        mpc_eps=1e-3,
        sens_mults=[0.6, 0.8, 1.0, 1.2, 1.5, 2.0],
    )
    c["N"] = len(c["poi"])
    c["PRP_route"] = tsp_route(c["poi"])
    c["T_cycle"] = route_period(c["PRP_route"], c["poi"], c)
    c["route_len"] = route_length(c["PRP_route"], c["poi"])
    c["A_max"] = [k * c["T_cycle"] for k in c["A_max_k"]]
    # MPC 视野：需覆盖完整一圈（K = N 步），预测时域取 3.5 个周期
    c.setdefault("mpc_K", c["N"])
    c["T_h"] = 3.5 * c["T_cycle"]
    c.update(overrides)
    return c


def feasibility_margin(c: dict) -> tuple[float, float]:
    """
    可行性必要条件（容量条件）：  sum_i 1/A_max_i  <=  N / T_cycle
    返回 (左式, 右式)；左式 <= 右式 才可能可行。
    """
    lhs = sum(1.0 / a for a in c["A_max"])
    rhs = c["N"] / c["T_cycle"]
    return lhs, rhs


# =====================================================================
# 4. 规划器
# =====================================================================
# 统一签名： planner(t, last_visit, pos, cfg, state) -> (target_index, new_state)

def _lv_safe(last_visit):
    """未访问(-inf)按第一次刷新时刻 0 处理，避免 inf 污染数值。"""
    lv = np.array(last_visit, dtype=float)
    lv[np.isinf(lv)] = 0.0
    return lv


@lru_cache(maxsize=None)
def _seqs(n: int, k: int, exclude: int = -1) -> tuple:
    """长度 k 的有序不重复访问序列（若 exclude>=0，则排除以其为首步的序列）。"""
    out = [s for s in itertools.permutations(range(n), k) if s[0] != exclude]
    return tuple(out)


def _mpc_eval(seq, t0, lv0, pos0, c, v=None):
    """
    评估一个候选序列（可指定统一航速 v）。

    约束：逐事件检查 峰值 AoI <= A_max。
    原实现只在序列末端查一次，MPC 会贴着阈值骑线，一有扰动就越界。

    返回 (t_end, energy, vio, recov, max_ratio)
    """
    v = c["v_max"] if v is None else v
    Th, A, N, poi = c["T_hover"], c["A_max"], c["N"], c["poi"]
    e_hover = Th * p_rotor(0.0, c)
    t, pos, lv, energy, vio = t0, pos0, list(lv0), 0.0, 0.0
    for idx in seq:
        d = math.dist(pos, poi[idx])
        tf = d / v
        energy += cruise_energy(d, v, c) + e_hover
        t_new = t + tf + Th
        for i in range(N):
            age = t_new - lv[i]
            if c.get("mpc_safety", False):
                age = age + math.dist(poi[idx], poi[i]) / v + Th
            slack = age - A[i]
            if slack > 0:
                vio += slack
        lv[idx] = t_new
        t, pos = t_new, poi[idx]
    max_ratio = 0.0
    for i in range(N):
        max_ratio = max(max_ratio, (t - lv[i]) / A[i])
    return t, energy, vio, 0.0, max_ratio

def planner_mpc(t, last_visit, pos, c, state):
    """滚动时域规划器（主方案）：访问序列 + 航速 联合决策。"""
    lv = _lv_safe(last_visit)
    N, K_max, T_h0 = c["N"], c["mpc_K"], c["T_h"]

    dists = [math.dist(pos, p) for p in c["poi"]]
    exclude = -1
    if min(dists) < 1e-6:
        exclude = int(np.argmin(dists))

    # ---- 第 1 步：序列选择（统一按 v_max 评估，保证可行域最大） ----
    best_seq, best_key = None, None
    Ks = [K_max] if c.get("mpc_exact_K", True) else list(range(1, K_max + 1))
    for K in Ks:
        for seq in _seqs(N, K, exclude):
            t_end, energy, vio, _, ratio = _mpc_eval(seq, t, lv, pos, c)
            if t_end - t > T_h0:                 # 预测时域硬截断（原实现中 T_h 是死参数）
                continue
            infeasible = 1 if vio > 1e-9 else 0
            # 三级字典序：可行性 > 能耗 > 末端新鲜度
            key = (infeasible, round(vio, 6), round(energy, 3), round(ratio, 6))
            if best_key is None or key < best_key:
                best_key, best_seq = key, seq

    if best_seq is None:
        return int(np.argmax(t - lv)), c["v_max"], state

    # ---- 第 2 步：航速寻优 ----
    # 目标是最小化"长期平均功率"而非"每米能耗"：
    # 悬停功耗 P(0)=168.5 W 明显高于巡航 P(15)=123 W，所以飞慢一点可降低悬停占比，
    # 平均功率反而下降（P(v) 在 ~12.5 m/s 附近最小）。故在可行速度中选平均功率最低者。
    v_best, pw_best = c["v_max"], None
    for vv in c.get("v_grid", [8 + 0.5 * i for i in range(15)]):
        te, en, vio, _, _ = _mpc_eval(best_seq, t, lv, pos, c, v=vv)
        if vio <= 1e-9:
            pw = en / (te - t)
            if pw_best is None or pw < pw_best:
                pw_best, v_best = pw, vv
    return int(best_seq[0]), float(v_best), state


def planner_prp(t, last_visit, pos, c, state):
    """周期固定路线基线（R2 F1 策略），恒速 v_fixed。"""
    R = c["PRP_route"]
    ptr = state.get("ptr", 0)
    return int(R[ptr % len(R)]), c["v_fixed"], {"ptr": ptr + 1}


def planner_index(t, last_visit, pos, c, state):
    """一步前瞻索引贪心（距离感知基线），恒速。"""
    lv = _lv_safe(last_visit)
    v, A, N, poi = c["v_max"], c["A_max"], c["N"], c["poi"]
    best_s, best_i = -float("inf"), 0
    for i in range(N):
        d = math.dist(pos, poi[i])
        score = (t - lv[i] + d / v) / A[i]
        if score > best_s + 1e-12:
            best_s, best_i = score, i
    return int(best_i), c["v_fixed"], state


def planner_laf(t, last_visit, pos, c, state):
    """最高年龄优先（Largest-Age-First，原 Greedy 实现），恒速。距离盲。"""
    lv = _lv_safe(last_visit)
    return int(np.argmax(t - lv)), c["v_fixed"], state


PLANNERS = {
    "MPC": planner_mpc,
    "PRP": planner_prp,
    "IDX": planner_index,
    "LAF": planner_laf,
}
PLANNER_LABEL = {
    "MPC": "MPC 滚动时域（基线对照）",
    "PRP": "PRP 周期路线（基线对照）",
    "IDX": "Index-Greedy 一步前瞻（基线）",
    "LAF": "LAF 最高年龄优先（基线）",
}
PLANNER_COLOR = {"MPC": "#185FA5", "PRP": "#1D9E75", "IDX": "#BA7517", "LAF": "#993C1D"}


# =====================================================================
# 5. 仿真内核
# =====================================================================
@dataclass
class Result:
    name: str
    E_bar: float = float("nan")     # 稳态平均功率 W
    A_bar: float = float("nan")     # 稳态系统 AAoI s
    A_bar_i: list = field(default_factory=list)
    V_cnt: int = 0                  # 稳态越界次数
    V_cnt_total: int = 0            # 全时域越界次数（含 warm-up）
    E_per_update: float = float("nan")   # 每次刷新能耗 J
    visits: list = field(default_factory=list)
    peak_ratio: float = 0.0         # 稳态最大 AoI/阈值 比
    T_steady: float = 0.0
    t_log: list = field(default_factory=list)
    A_log: list = field(default_factory=list)
    v_log: list = field(default_factory=list)
    tgt_log: list = field(default_factory=list)


def run_simulation(strategy: str, c: dict) -> Result:
    """事件驱动仿真主循环。"""
    N, poi, A = c["N"], c["poi"], c["A_max"]
    T_sim, T_warm, Th = c["T_sim"], c["T_warmup"], c["T_hover"]
    planner = PLANNERS[strategy]
    e_hover = Th * p_rotor(0.0, c)
    res = Result(name=strategy)

    t, pos = 0.0, c["depot"]
    lv = np.full(N, -np.inf)
    state = {}
    steady_E = 0.0
    steady_intA = np.zeros(N)
    steady_updates = 0
    visits = np.zeros(N, dtype=int)
    V_total = 0

    while t < T_sim:
        target, v, state = planner(t, lv, pos, c, state)
        target = int(target)
        d = math.dist(pos, poi[target])
        tf = d / v
        t_new = t + tf + Th
        energy = cruise_energy(d, v, c) + e_hover

        lvs = _lv_safe(lv)
        # ---- 越界统计（事件完成时刻，重置前峰值）----
        for i in range(N):
            if t_new - lvs[i] > A[i]:
                V_total += 1
                if t_new > T_warm:
                    res.V_cnt += 1

        # ---- 稳态段闭式积分 ----
        if t_new > T_warm:
            t0s = max(t, T_warm)
            dt = t_new - t0s
            if dt > 0:
                steady_E += energy * dt / max(t_new - t, 1e-12)
                for i in range(N):
                    a0 = t0s - lvs[i]
                    a1 = t_new - lvs[i]
                    steady_intA[i] += (a0 + a1) / 2 * dt
                steady_updates += 1
                visits[target] += 1
                A_after = t_new - lvs
                A_after[target] = 0.0
                res.t_log.append(t_new)
                res.A_log.append(A_after.tolist())
                res.v_log.append(float(v))
                res.tgt_log.append(int(target) + 1)
                res.peak_ratio = max(res.peak_ratio, float(np.max((t_new - lvs) / np.array(A))))

        lv[target] = t_new
        pos = poi[target]
        t = t_new

    T_steady = t - T_warm
    res.T_steady = T_steady
    if T_steady > 0:
        res.E_bar = steady_E / T_steady
        res.A_bar_i = (steady_intA / T_steady).tolist()
        res.A_bar = float(np.mean(res.A_bar_i))
        res.E_per_update = steady_E / max(steady_updates, 1)
        res.visits = visits.tolist()
    res.V_cnt_total = V_total
    return res


# =====================================================================
# 6. 解析校验：R2 算法 1（周期路线稳态 AAoI）
# =====================================================================
def aa_oi_analytic(route, c: dict) -> float:
    """周期路线下系统稳态 AAoI 解析值（AoI 锯齿三角形面积和 / 周期）。"""
    poi, Th, v, N = c["poi"], c["T_hover"], c["v_fixed"], len(c["poi"])
    n = len(route)
    T = route_period(route, poi, c)
    visit_t, acc = [], 0.0
    for k in range(n):
        acc += math.dist(poi[route[k]], poi[route[(k + 1) % n]]) / v + Th
        visit_t.append(acc)
    A_i = []
    for i in range(N):
        times = [visit_t[k] for k in range(n) if route[k] == i]
        if not times:                      # 未被访问
            A_i.append(float("inf"))
            continue
        ext = sorted([x - T for x in times] + times)
        gaps = np.diff(ext)
        A_i.append(float(sum(g ** 2 / 2 for g in gaps) / T))
    return float(np.mean(A_i))


def lower_bound_aoi(c: dict) -> float:
    """每周期每点访问一次时 AAoI = T_cycle/2，作为该策略族的下界参考。"""
    return c["T_cycle"] / 2.0
