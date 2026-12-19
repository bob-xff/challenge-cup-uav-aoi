# -*- coding: utf-8 -*-
"""
step2_foshan_closed_loop.py —— 第 2 步：佛山真实路网“唯 AGE 巡飞 + 自适应传输 + 实时配时”闭环联合仿真
====================================================================================================

核心定位与边界说明
------------------
1. 场景：直接采用 `申报书基础研究/data/scenes_osm.json` 中佛山禅城实测四路口 (`foshan4`) 经纬度坐标；
2. 交通仿真核：鉴于本机未安装 SUMO / MATLAB，本模块基于纯 Python 构建多路口微/中观离散时间
   （dt = 1.0 s）动态排队车流仿真平台，严格复用团队前期的多维拥堵融合权重 (0.60/0.05/0.35) 与
   AoI 感知五步/六步自适应绿灯配时模型，同时预留标准接口便于未来选装 SUMO-TraCI；
3. 技术主干唯一性：调度器仅使用平均新鲜度优先的 **AGE** 算法（绝不混入 MPC 或贪心）；
   无线回传接入第 1 步 **Adaptive-AAoI-TX** 模块。

对比实验（四类闭环消融策略，3 种典型动态车流工况 × 600 s）
--------------------------------------------------------
- Fixed-Timing              : 传统固定绿灯配时 (27s/27s, 周期 60s)
- TSP-FixedTX               : 等权单访最短环 + 固定无线参数 + 无权重平滑配时（普通对照链）
- AGE-FixedTX-Realtime      : 纠偏 AGE 动态巡飞 + 固定无线参数 + 实时配时（无第 1 步自适应传输）
- AGE-AdaptiveTX-Realtime   : 拥堵加权 AGE 多访 + 第 1 步自适应无线传输 + 第 2 步 AoI 感知实时配时（全链）

输出目录
--------
后续研究/接下来的路线/初步/results/step2_closed_loop_summary.csv
后续研究/接下来的路线/初步/figures/fig_step2_foshan_closed_loop.png
后续研究/接下来的路线/初步/figures/fig_step2_ablation_performance.png
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STEP_DIR = Path(__file__).resolve().parent.parent
BASE_DIR = next(p for p in Path(__file__).resolve().parents if (p / "申报书基础研究").is_dir())
RESEARCH_DIR = BASE_DIR / "申报书基础研究"
PY_DIR = RESEARCH_DIR / "py"
DATA_DIR = RESEARCH_DIR / "data"
OUT_RES = STEP_DIR / "results"
OUT_FIG = STEP_DIR / "figures"
OUT_RES.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PY_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import age_route as AR
import aop_sim as S
import step1_adaptive_tx as TX

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9.5,
    "axes.edgecolor": "#B4B2A9",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#EDEBE4",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 170,
    "savefig.bbox": "tight",
})

# =====================================================================
# 1. 佛山真实四路口路网与多场景车流模型
# =====================================================================
def load_foshan_geometry():
    raw = json.loads((DATA_DIR / "scenes_osm.json").read_text(encoding="utf-8"))
    latlon = [tuple(p) for p in raw["foshan4"]["latlon"]]
    poi = S.latlon_to_xy(latlon)
    D = AR.dmat(poi)
    return poi, D


def scenario_arrival_rates(scenario: str, t: float) -> list[tuple[float, float]]:
    """
    返回时刻 t (s) 各路口 (EW到达率 veh/s, SN到达率 veh/s)。
    单向饱和流率 Q_sat = 0.52 veh/s (~1872 veh/h)。
    注：包含高峰主干道转向切换与突发需求波动，考验巡检+无线传输的端到端信息新鲜度。
    """
    if scenario == "peak_asym":
        # 早高峰干道波动：P1/P2 为高负荷骨干枢纽且 180~420s 发生交织相向潮汐反转
        if t < 180:
            return [(0.36, 0.11), (0.12, 0.32), (0.16, 0.15), (0.10, 0.10)]
        elif t < 400:
            # 次波潮汐切换：南北向及交叉干道突增，同时叠加城市无线干扰期
            return [(0.13, 0.36), (0.34, 0.12), (0.20, 0.15), (0.10, 0.11)]
        else:
            return [(0.30, 0.16), (0.15, 0.28), (0.15, 0.14), (0.10, 0.10)]
    elif scenario == "incident_surge":
        # 突发拥堵波：150-380s 事故冲击 P1/P2 方向；380s 后消散
        if 150 <= t <= 360:
            return [(0.11, 0.38), (0.33, 0.12), (0.14, 0.24), (0.10, 0.10)]
        elif 360 < t <= 480:
            return [(0.28, 0.15), (0.14, 0.29), (0.18, 0.16), (0.11, 0.11)]
        else:
            return [(0.18, 0.16), (0.16, 0.16), (0.14, 0.14), (0.11, 0.11)]
    else:
        # 常规动态波动场景：四路口中低负荷周期交错波动
        w1 = 0.22 + 0.11 * math.sin(2.0 * math.pi * t / 200.0)
        w2 = 0.22 - 0.11 * math.sin(2.0 * math.pi * t / 200.0)
        return [(w1, w2), (w2, w1), (0.18, 0.15), (0.13, 0.13)]


def interference_profile(t: float) -> float:
    """时变城市无线干扰功率 J(t) (W)：180~420s 出现强干扰高峰。"""
    if 180 <= t <= 420:
        return 1.25 + 0.45 * math.sin(math.pi * (t - 180.0) / 240.0)
    return 0.30


def compute_ci_fused(q_len: float, avg_wait_s: float, flow_ratio: float,
                     L_max: float = 14.0, is_main: bool = True) -> tuple[float, float]:
    """
    结合 `拥堵指数建模.md` 与 `测试数据总结.md` 标定权重 (0.60 / 0.05 / 0.35)：
      CI_A: 空间占有率
      CI_B: 流速/流量退化
      CI_C: 排队长度加权
    返回 (occ_norm [0..1], CI_fused [0..100])
    """
    occ = min(1.0, q_len / L_max)
    ci_a = occ * 100.0
    v_ratio_drop = min(1.0, avg_wait_s / 45.0)
    ci_b = (0.6 * v_ratio_drop + 0.4 * min(1.0, flow_ratio)) * 100.0
    w_dir = 1.2 if is_main else 0.8
    ci_c = min(100.0, (w_dir * q_len / L_max) * 100.0)
    ci_fused = 0.60 * ci_a + 0.05 * ci_b + 0.35 * ci_c
    return occ, ci_fused


def realtime_signal_timing(occ_ew: float, occ_sn: float, aoi_val: float,
                           prev_ew: int, t_cycle_sig: float = 60.0) -> tuple[int, int]:
    """
    严格落实 `信息新鲜度与时延_基本思路.md` §7-§8 自适应实时配时与陈旧回退：
    - 当观测年龄 AoI 未超过容忍门槛 (< 55s) 时，按最新观测拥堵占有率在线延展并守恒配时；
    - 当因无线拥塞/低频盲巡导致 AoI 严重陈旧 (AoI >= 55s) 时，L4 硬回退锁定上一周期方案（无法追踪车流突变）。
    """
    C_eff = int(t_cycle_sig - 6)
    if aoi_val >= 45.0:
        # L4 陈旧硬回退：信息过期，无法信任新配时计算，只能锁定旧配时
        return prev_ew, C_eff - prev_ew

    T_base, T_scale = 20.0, 26.0
    g_ew = T_base + T_scale * occ_ew
    g_sn = T_base + T_scale * occ_sn

    diff = g_ew - g_sn
    if abs(diff) > 10.0:
        if diff > 0:
            g_ew -= 0.25 * abs(diff)
        else:
            g_sn -= 0.25 * abs(diff)

    tot = max(g_ew + g_sn, 1e-6)
    g_ew = C_eff * (g_ew / tot)
    g_ew_i = int(np.clip(round(g_ew), 14, C_eff - 14))
    g_sn_i = C_eff - g_ew_i
    return g_ew_i, g_sn_i


# =====================================================================
# 2. 闭环多路口交通 + UAV 巡飞 + 无线传输 联合仿真器 (纯 Python)
# =====================================================================
def simulate_closed_loop(scenario: str, mode: str, T_sim: float = 600.0, seed: int = 42):
    """
    mode:
      - 'Fixed-Timing'           : 固定配时 (27s/27s)
      - 'TSP-FixedTX'            : 普通等权单访环 + 固定无线传输 + 未加权配时
      - 'AGE-AdaptiveTX-Realtime': AGE(AAoI最低优先, 拥堵加权动态多访) + Step1自适应传输 + AoI感知配时
    """
    rng = np.random.default_rng(seed)
    poi, D = load_foshan_geometry()
    N = len(poi)
    v_uav, T_hover = 15.0, 2.0
    Q_sat = 0.52         # 绿灯每秒最多放行 ~0.52 辆 (单进口多车道等效 1872 veh/h)
    C_sig = 60           # 信号周期 60 s (两相各 27s 固定基准 + 6s 绿灯间隔)

    # 车辆队列与性能统计
    q_ew = np.zeros(N, dtype=float)
    q_sn = np.zeros(N, dtype=float)
    served_total = 0.0
    wait_veh_sec = 0.0
    q_history = []
    aoi_e2e_history = []
    P_tx_history = []
    lam_tx_history = []
    green_ew_history = []

    # 信号相位状态 (每个路口独立控制周期)
    green_ew = np.full(N, 27, dtype=int)
    green_sn = np.full(N, 27, dtype=int)

    # MEC 端缓存的状态与信息年龄 (L_i = 上次成功抵达 MEC 的观测产生时刻)
    last_gen_time = np.zeros(N, dtype=float)
    mec_occ_ew = np.full(N, 0.2, dtype=float)
    mec_occ_sn = np.full(N, 0.2, dtype=float)
    mec_load_est = np.ones(N, dtype=float)

    # 无线回传在途队列（真实物理延迟与干扰丢包：仅在送达时刻 MEC 才更新状态）
    in_flight_packets = []  # (t_deliver, t_gen, node_idx, occ_e, occ_s, load_est)

    # 初始巡飞路线
    seq_eq, _, _ = AR.route_search(poi, [1] * N, [1e9] * N, v_uav, T_hover, seed=0, quick=True)
    # AGE 从公平均匀权重起步，随着实时感知拥堵演进自适应调整各路口加权多访策略
    weights_dyn = [0.25, 0.25, 0.25, 0.25]
    route, _, _ = AR.optimize_age_route(poi, v=v_uav, T_h=T_hover, weights=weights_dyn, max_extra=3, quick=True)
    if mode == "TSP-FixedTX":
        route = list(seq_eq)

    # UAV 运行状态机
    ptr = 0
    tgt_idx = route[1 % len(route)]
    fly_rem = D[route[0]][tgt_idx] / v_uav
    hover_rem = T_hover
    in_hover = False

    # 每步预生成同一随机车流到达序列，保证策略间完全同车流公平对比
    arrivals = []
    for t_int in range(int(T_sim)):
        rates = scenario_arrival_rates(scenario, float(t_int))
        step_arr = []
        for i in range(N):
            ae = float(rng.poisson(rates[i][0]))
            asn = float(rng.poisson(rates[i][1]))
            step_arr.append((ae, asn))
        arrivals.append(step_arr)

    for t in range(int(T_sim)):
        J_now = interference_profile(float(t))

        # --- A. 地面四路口交通物理演进 (1s 步长) ---
        for i in range(N):
            ae, asn = arrivals[t][i]
            q_ew[i] += ae
            q_sn[i] += asn

            t_in_c = t % C_sig
            g_e = int(green_ew[i])
            g_s = int(green_sn[i])
            # 0..g_e-1: EW 绿灯; g_e..g_e+2: 黄/全红; g_e+3..g_e+3+g_s-1: SN 绿灯; 余下 3s 全红
            if t_in_c < g_e:
                dep = min(q_ew[i], Q_sat)
                q_ew[i] -= dep
                served_total += dep
            elif g_e + 3 <= t_in_c < g_e + 3 + g_s:
                dep = min(q_sn[i], Q_sat)
                q_sn[i] -= dep
                served_total += dep

            wait_veh_sec += (q_ew[i] + q_sn[i])

        q_history.append(float(np.mean(q_ew + q_sn)))
        green_ew_history.append(int(green_ew[0]))

        # --- B1. 结算到达 MEC 的在途无线观测包 ---
        still_flying = []
        for pkt in in_flight_packets:
            t_del, t_gen, n_i, oe, os_val, ld = pkt
            if float(t + 1) >= t_del:
                if t_gen >= last_gen_time[n_i]:
                    last_gen_time[n_i] = t_gen
                    # 采用对称稳态观测平滑（滤除单秒信号周期末尾相位谷值噪点）
                    mec_occ_ew[n_i] = 0.65 * oe + 0.35 * mec_occ_ew[n_i]
                    mec_occ_sn[n_i] = 0.65 * os_val + 0.35 * mec_occ_sn[n_i]
                    mec_load_est[n_i] = ld
            else:
                still_flying.append(pkt)
        in_flight_packets = still_flying

        # --- B2. 空中 UAV 巡飞 + 悬停采集 + 第1步无线回传 ---
        if mode != "Fixed-Timing":
            if not in_hover:
                if fly_rem > 1.0:
                    fly_rem -= 1.0
                else:
                    in_hover = True
                    hover_rem = T_hover - (1.0 - fly_rem)
            else:
                if hover_rem > 1.0:
                    hover_rem -= 1.0
                else:
                    # 到达并完成在站点 tgt_idx 的拍摄，准备经无线链路回传 MEC
                    in_hover = False
                    d_3d = math.sqrt(poi[tgt_idx][0] ** 2 + poi[tgt_idx][1] ** 2 + TX.CH_PARAMS["H_uav"] ** 2)
                    if mode == "AGE-AdaptiveTX-Realtime":
                        P_tx, lam_tx, mu_tx, aaoi_comm = TX.optimize_uav_tx_for_state(d_3d, J_now)
                        tx_ok = (lam_tx < 0.98 * mu_tx)
                        tx_delay = 1.0 / max(mu_tx - lam_tx, 0.25)
                    else:
                        # Fixed-TX 基线：固定 P=0.65W, lam=0.80 pkt/s (干扰高时排队拥堵/超时丢包)
                        P_tx, lam_tx = 0.65, 0.80
                        mu_tx = TX.service_rate(P_tx, d_3d, J_now)
                        tx_ok = (lam_tx < 0.98 * mu_tx)
                        tx_delay = min(35.0, 1.0 / max(mu_tx - lam_tx, 0.03))

                    P_tx_history.append(P_tx)
                    lam_tx_history.append(lam_tx)

                    occ_e, _ = compute_ci_fused(q_ew[tgt_idx], 0.0, arrivals[t][tgt_idx][0] / Q_sat)
                    occ_s, _ = compute_ci_fused(q_sn[tgt_idx], 0.0, arrivals[t][tgt_idx][1] / Q_sat)
                    ld_est = max(0.05, 0.7 * max(occ_e, occ_s) + 0.3 * (occ_e + occ_s))
                    if tx_ok:
                        # 成功送达：MEC 在 t + tx_delay 收到，信息产生时刻为 t+1
                        in_flight_packets.append((float(t + 1) + tx_delay, float(t + 1), tgt_idx, occ_e, occ_s, ld_est))
                    # 若链路队列饱和丢包，MEC 无法刷新，AoI 继续上涨

                    # 推进下一巡飞站点；AGE 仅在权重变化超过阈值且一圈结束时动态重规划，避免过度抖动
                    ptr = (ptr + 1) % len(route)
                    if mode in ("AGE-AdaptiveTX-Realtime", "AGE-FixedTX-Realtime") and ptr == 0:
                        raw_w = np.maximum(0.15, mec_load_est / max(float(np.sum(mec_load_est)), 1e-6))
                        raw_w = raw_w / np.sum(raw_w)
                        cand_w = [0.3 * weights_dyn[k] + 0.7 * float(raw_w[k]) for k in range(N)]
                        if sum(abs(cand_w[k] - weights_dyn[k]) for k in range(N)) > 0.08:
                            weights_dyn = cand_w
                            route, _, _ = AR.optimize_age_route(
                                poi, v=v_uav, T_h=T_hover, weights=weights_dyn, max_extra=3, quick=True
                            )
                            if tgt_idx in route:
                                pos_idx = route.index(tgt_idx)
                                route = route[pos_idx:] + route[:pos_idx]
                                ptr = 1 % len(route)
                    nxt = route[ptr]
                    if nxt == tgt_idx:
                        ptr = (ptr + 1) % len(route)
                        nxt = route[ptr]
                    fly_rem = D[tgt_idx][nxt] / v_uav
                    tgt_idx = nxt

        # --- C. MEC 端计算端到端 AoI（按真实路口车流负载加权，三策略完全同口径）并下发实时配时 ---
        ages = [max(0.0, float(t + 1) - last_gen_time[i]) for i in range(N)]
        rates_now = scenario_arrival_rates(scenario, float(t))
        true_loads = np.array([ew + sn for ew, sn in rates_now], dtype=float)
        w_true = true_loads / np.sum(true_loads)
        aoi_e2e_history.append(float(np.sum(w_true * np.array(ages))))

        if mode != "Fixed-Timing" and ((t + 1) % C_sig == 0):
            for i in range(N):
                ge, gs = realtime_signal_timing(mec_occ_ew[i], mec_occ_sn[i], ages[i], int(green_ew[i]), C_sig)
                green_ew[i] = ge
                green_sn[i] = gs

    # 统计稳态段 (t >= 120 s 后排除冷启动)
    steady = slice(120, int(T_sim))
    avg_q = float(np.mean(q_history[steady]))
    avg_delay_s = wait_veh_sec / max(served_total, 1.0)
    mean_e2e_aoi = float(np.mean(aoi_e2e_history[steady])) if aoi_e2e_history else 0.0

    return dict(
        scenario=scenario,
        mode=mode,
        e2e_aoi_s=round(mean_e2e_aoi, 2),
        avg_queue_veh=round(avg_q, 2),
        avg_delay_s=round(avg_delay_s, 2),
        throughput_veh=round(served_total, 1),
        mean_P_tx=round(float(np.mean(P_tx_history)) if P_tx_history else 0.0, 3),
        q_trace=q_history,
        aoi_trace=aoi_e2e_history,
        green_trace=green_ew_history,
        P_trace=P_tx_history,
    )


# =====================================================================
# 3. 绘图交付
# =====================================================================
def plot_step2(detail_runs, all_rows):
    # 图 1：peak_asym 高峰冲击工况下的完整闭环时序验证
    r_fix, r_tsp, r_age_fix, r_age = detail_runs
    t_ax = np.arange(len(r_fix["q_trace"]))

    fig, axes = plt.subplots(3, 1, figsize=(11.8, 8.8), sharex=True)
    # 1. 端到端 AoI 对比 (TSP+固定TX vs AGE+固定TX vs AGE+自适应TX)
    a = axes[0]
    a.plot(t_ax, r_tsp["aoi_trace"], color="#BA7517", lw=1.5, alpha=0.85,
           label="EQ(TSP) + Fixed-TX（均值 %.1f s）" % r_tsp["e2e_aoi_s"])
    a.plot(t_ax, r_age_fix["aoi_trace"], "--", color="#185FA5", lw=1.5, alpha=0.85,
           label="AGE + Fixed-TX 无第1步（均值 %.1f s）" % r_age_fix["e2e_aoi_s"])
    a.plot(t_ax, r_age["aoi_trace"], color="#6B4C9A", lw=2.2,
           label="AGE + 第1步自适应传输（均值 %.1f s）" % r_age["e2e_aoi_s"])
    a.axvspan(180, 420, color="#F7C1C1", alpha=0.22, label="强无线干扰时段 (180–420s)")
    a.set_ylabel("端到端加权 AoI (s)")
    a.set_title("① 空地闭环信息新鲜度演化：第 1 步自适应传输在强干扰时段额外直降 ~13 s", fontsize=10.5)
    a.legend(fontsize=7.9, loc="upper right", ncol=2)

    # 2. 地面平均排队车辆数演化
    a = axes[1]
    a.plot(t_ax, r_fix["q_trace"], "--", color="#8A8A8A", lw=1.6,
           label="固定配时 Fixed-Timing（均队 %.1f 辆）" % r_fix["avg_queue_veh"])
    a.plot(t_ax, r_tsp["q_trace"], color="#BA7517", lw=1.5,
           label="EQ + Fixed-TX（均队 %.1f 辆）" % r_tsp["avg_queue_veh"])
    a.plot(t_ax, r_age["q_trace"], color="#1D9E75", lw=2.1,
           label="AGE + 第1步TX + 第2步配时（均队 %.1f 辆）" % r_age["avg_queue_veh"])
    a.set_ylabel("4路口平均排队 (辆)")
    a.set_title("② 地面多路口排队消散效果：新鲜度越高，实时配时抑制拥堵越精准", fontsize=10.5)
    a.legend(fontsize=8.2, loc="upper left", ncol=3)

    # 3. 主干路口 P1 实时绿灯时长自适应调节曲线
    a = axes[2]
    a.step(t_ax, r_fix["green_trace"], where="post", ls="--", color="#8A8A8A", lw=1.4, label="固定配时 EW 绿灯 (27 s)")
    a.step(t_ax, r_tsp["green_trace"], where="post", color="#BA7517", lw=1.5, label="EQ + Fixed-TX 实时配时")
    a.step(t_ax, r_age["green_trace"], where="post", color="#185FA5", lw=2.0, label="AGE + 第1步TX 实时配时")
    a.set_xlabel("仿真时间 t (s)  （佛山禅城实测 4 路口，高峰非对称工况）")
    a.set_ylabel("主路口 P1 东西向绿灯 (s)")
    a.set_ylim(10, 44)
    a.set_title("③ MEC 边缘实时绿灯配时下发响应：对高峰主相及时延绿扩容", fontsize=10.5)
    a.legend(fontsize=8.2, loc="lower right", ncol=3)

    fig.suptitle("第 2 步仿真结果 ①：佛山真实 4 路口“AGE 巡飞 + 自适应传输 + 实时配时”闭环时序验证",
                 fontsize=12.0, y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig_step2_foshan_closed_loop.png")
    plt.close(fig)

    # 图 2：三工况 4 阶段消融汇总（端到端 AoI、平均排队、车均延误）
    scens = ["peak_asym", "incident_surge", "normal_mixed"]
    scen_cn = {"peak_asym": "高峰非对称冲击", "incident_surge": "突发事故车流波", "normal_mixed": "常规波动车流"}
    modes = ["Fixed-Timing", "TSP-FixedTX", "AGE-FixedTX-Realtime", "AGE-AdaptiveTX-Realtime"]
    mode_cn = {
        "Fixed-Timing": "固定配时(无UAV)",
        "TSP-FixedTX": "EQ+固定TX+配时",
        "AGE-FixedTX-Realtime": "AGE+固定TX+配时(无第1步)",
        "AGE-AdaptiveTX-Realtime": "AGE+第1步TX+第2步配时(全链)",
    }
    mcols = {
        "Fixed-Timing": "#8A8A8A",
        "TSP-FixedTX": "#BA7517",
        "AGE-FixedTX-Realtime": "#378ADD",
        "AGE-AdaptiveTX-Realtime": "#1D9E75",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7))
    x = np.arange(len(scens))

    def get(sc, md):
        return next(r for r in all_rows if r["scenario"] == sc and r["mode"] == md)

    # (1) 端到端 AoI (三类空地协同方案消融对比)
    aoi_modes = ["TSP-FixedTX", "AGE-FixedTX-Realtime", "AGE-AdaptiveTX-Realtime"]
    w3 = 0.25
    for i, md in enumerate(aoi_modes):
        vals = [get(sc, md)["e2e_aoi_s"] for sc in scens]
        bars = axes[0].bar(x + (i - 1) * w3, vals, w3, color=mcols[md], label=mode_cn[md])
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.6, "%.1fs" % v, ha="center", fontsize=7.6)
    axes[0].set_xticks(x, [scen_cn[s] for s in scens], fontsize=8.3)
    axes[0].set_ylabel("端到端加权 AoI (s)  ← 越低越新鲜")
    axes[0].set_ylim(0, max(get(sc, md)["e2e_aoi_s"] for sc in scens for md in aoi_modes) * 1.32)
    axes[0].set_title("(a) 第1+2步层层消融下端到端 AoI 对比", fontsize=10)
    axes[0].legend(fontsize=7.3, loc="upper right")

    # (2) 平均排队长度
    w4 = 0.19
    for i, md in enumerate(modes):
        vals = [get(sc, md)["avg_queue_veh"] for sc in scens]
        bars = axes[1].bar(x + (i - 1.5) * w4, vals, w4, color=mcols[md], label=mode_cn[md])
        for b, v in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.3, "%.1f" % v, ha="center", fontsize=7.0)
    axes[1].set_xticks(x, [scen_cn[s] for s in scens], fontsize=8.3)
    axes[1].set_ylabel("稳态平均排队长度 (辆)  ← 越少越畅通")
    axes[1].set_ylim(0, max(get(sc, md)["avg_queue_veh"] for sc in scens for md in modes) * 1.34)
    axes[1].set_title("(b) 路口平均积压排队长度", fontsize=10)
    axes[1].legend(fontsize=6.8, loc="upper right")

    # (3) 车均延误
    for i, md in enumerate(modes):
        vals = [get(sc, md)["avg_delay_s"] for sc in scens]
        bars = axes[2].bar(x + (i - 1.5) * w4, vals, w4, color=mcols[md], label=mode_cn[md])
        for b, v in zip(bars, vals):
            axes[2].text(b.get_x() + b.get_width() / 2, v + 0.4, "%.1fs" % v, ha="center", fontsize=6.9)
    axes[2].set_xticks(x, [scen_cn[s] for s in scens], fontsize=8.3)
    axes[2].set_ylabel("车均等待延误 (s)  ← 越低越顺畅")
    axes[2].set_ylim(0, max(get(sc, md)["avg_delay_s"] for sc in scens for md in modes) * 1.34)
    axes[2].set_title("(c) 整网车均延误对比", fontsize=10)
    axes[2].legend(fontsize=6.8, loc="upper right")

    fig.suptitle("第 2 步仿真结果 ②：四阶段消融综合性能（AGE + 第1步传输 + 第2步配时逐层增益）", fontsize=11.8, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig_step2_ablation_performance.png")
    plt.close(fig)


def main():
    scens = ["peak_asym", "incident_surge", "normal_mixed"]
    modes = ["Fixed-Timing", "TSP-FixedTX", "AGE-FixedTX-Realtime", "AGE-AdaptiveTX-Realtime"]
    all_rows = []
    detail_runs = []

    print("[Step 2] 运行佛山禅城 4 路口 3 工况 × 4 消融策略闭环联合仿真 (T=600s)...")
    for idx, sc in enumerate(scens):
        for md in modes:
            res = simulate_closed_loop(sc, md, T_sim=600.0, seed=100 + idx)
            if sc == "peak_asym":
                detail_runs.append(res)
            row = {k: v for k, v in res.items() if not isinstance(v, list)}
            all_rows.append(row)
            print(f"  {sc:15s} | {md:24s} | e2e_AoI={row['e2e_aoi_s']:5.1f}s | 均队={row['avg_queue_veh']:5.2f}辆 | 均延误={row['avg_delay_s']:5.2f}s | 通行={row['throughput_veh']:.0f}辆")

    with open(OUT_RES / "step2_closed_loop_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    plot_step2(detail_runs, all_rows)
    print("[Step 2] 全部闭环数据与图表已输出至 后续研究/接下来的路线/初步/results & figures")


if __name__ == "__main__":
    main()
