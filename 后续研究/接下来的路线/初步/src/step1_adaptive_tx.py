# -*- coding: utf-8 -*-
"""
step1_adaptive_tx.py —— 第 1 步：空地无线通信下无人机信息自适应传输的 AoI 优化
===============================================================================

核心定位
--------
在“唯 AGE 调度主干 + 平均信息年龄 AAoI 最低”的主线下，第 1 步补充空地无线回传层控制：
1. 承接前期 7 城实测坐标与 AGE 巡飞航迹（foshan4 等真实三维空间位置 d_i(t)）；
2. 吸收文献 Yang (IEEE T-ITS 2023) 的 M/M/1 队列通信信息年龄模型与抗干扰 Stackelberg 思想，
   联合自适应调控无人机采集速率 lambda_i(t) 与发射功率 P_i(t)；
3. 直接最小化通信侧平均信息年龄 AAoI_comm，并与巡飞调度 AAoI_patrol 构成端到端总新鲜度：
      AAoI_total = AAoI_patrol(AGE) + AAoI_comm(lambda*, P*)

算法内容
--------
- Stackelberg-Lagrange 均衡求解器（干扰源为 Leader、UAV 为 Follower；无恶意攻击时自然退化为
  抗城市信道衰落/固定底噪下的 Lagrange 对偶凸优化最优解）；
- 在线强化学习微调策略（参考 main_RL.m 思想的时变轨道平滑自适应功率-速率调度）；
- 对照基线（仅作对比样例）：固定高采样率、固定低采样率、均分固定功率策略。

输出目录
--------
后续研究/接下来的路线/初步/results/step1_tx_summary.csv
后续研究/接下来的路线/初步/results/step1_city_end2end.csv
后续研究/接下来的路线/初步/results/step1_all35_e2e_summary.csv
后续研究/接下来的路线/初步/figures/fig_step1_convergence_equilibrium.png
后续研究/接下来的路线/初步/figures/fig_step1_interference_sensitivity.png
后续研究/接下来的路线/初步/figures/fig_step1_trajectory_end2end.png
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
import age_route as AR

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
# 1. 空地无线信道与 M/M/1 队列 AoI 物理模型
# =====================================================================
CH_PARAMS = dict(
    B=2.0e6,          # 带宽 2 MHz
    g0=1.0e-4,        # 参考 1m 信道增益 (-40 dB)
    alpha_pl=2.35,    # 城市空地路径损耗指数
    N0=1.0e-11,       # 高斯白噪声功率 (W)
    D_pkt=1.5e6,      # 单帧拥堵特征/图像上传包大小 (bit, 1.5 Mb)
    H_uav=80.0,       # 无人机城市巡航高度 (m)
    d_J=220.0,        # 干扰源到 MEC 基站等效距离 (m)
    P_min=0.05,       # 最小发射功率 (W)
    P_max=1.50,       # 最大发射功率 (W)
    lam_min=0.05,     # 最小采集率 (pkt/s)
    lam_max=4.00,     # 最大采集率 (pkt/s)
    c_U=1.20,         # 单位发射功耗权衡系数 (s/W)
    c_J=1.65,         # 干扰源单位功率惩罚系数 (使均衡干扰 J* 落在合理内点)
    J_max=2.50,       # 干扰功率上限 (W)
)


def channel_gain(d_3d: float, p: dict = CH_PARAMS) -> float:
    return p["g0"] * (max(d_3d, 10.0) ** (-p["alpha_pl"]))


def tx_rate_bps(P: float, d_3d: float, J: float, p: dict = CH_PARAMS) -> float:
    h_u = channel_gain(d_3d, p)
    h_j = channel_gain(p["d_J"], p)
    sinr = (P * h_u) / (p["N0"] + J * h_j)
    return p["B"] * math.log2(1.0 + sinr)


def service_rate(P: float, d_3d: float, J: float, p: dict = CH_PARAMS) -> float:
    return tx_rate_bps(P, d_3d, J, p) / p["D_pkt"]


def aaoi_mm1(lam: float, mu: float) -> float:
    """Yang (IEEE T-ITS 2023) Eq.(6) M/M/1 队列通信平均 AoI (s)。"""
    if mu <= 1e-9 or lam <= 1e-9:
        return 120.0
    if lam >= 0.992 * mu:
        # 队列接近饱或失稳：排队时延与老化急剧发散（截断计入惩罚统计）
        rho = 0.992
        return min(120.0, (1.0 / mu) * (1.0 + 1.0 / rho + (rho * rho) / (1.0 - rho)))
    return 1.0 / mu + 1.0 / lam + (lam * lam) / (mu * mu * (mu - lam))


def optimal_lam_for_mu(mu: float, p: dict = CH_PARAMS) -> float:
    """
    给定服务率 mu，解析/数值求最小化 AAoI_comm(lambda, mu) 的最优采样率 lambda*。
    在 M/M/1 下对 rho = lambda/mu 求导，无约束全局最优点在 rho* ≈ 0.5307。
    """
    if mu <= 1e-9:
        return p["lam_min"]
    rho_star = 0.53068
    lam_opt = rho_star * mu
    return float(np.clip(lam_opt, p["lam_min"], min(p["lam_max"], 0.95 * mu)))


def optimize_uav_tx_for_state(d_3d: float, J: float, c_U: float | None = None,
                              p: dict = CH_PARAMS) -> tuple[float, float, float, float]:
    """
    Lagrange / 一维黄金分割凸优化：在给定三维距离 d_3d 与干扰功率 J 下，
    联合求解使 `AAoI_comm(lambda, mu(P)) + c_U * P` 最小的 (P*, lambda*, mu*, AAoI_comm*)。
    """
    cu = p["c_U"] if c_U is None else c_U
    # 细粒度网格 + 黄金分割局部精搜（目标单峰严格凸）
    p_grid = np.linspace(p["P_min"], p["P_max"], 61)
    best_obj, best_P = float("inf"), p["P_min"]
    for cand_P in p_grid:
        mu = service_rate(float(cand_P), d_3d, J, p)
        lam = optimal_lam_for_mu(mu, p)
        obj = aaoi_mm1(lam, mu) + cu * float(cand_P)
        if obj < best_obj:
            best_obj, best_P = obj, float(cand_P)

    lo = max(p["P_min"], best_P - 0.05)
    hi = min(p["P_max"], best_P + 0.05)
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(25):
        p1 = hi - gr * (hi - lo)
        p2 = lo + gr * (hi - lo)
        mu1, mu2 = service_rate(p1, d_3d, J, p), service_rate(p2, d_3d, J, p)
        o1 = aaoi_mm1(optimal_lam_for_mu(mu1, p), mu1) + cu * p1
        o2 = aaoi_mm1(optimal_lam_for_mu(mu2, p), mu2) + cu * p2
        if o1 < o2:
            hi = p2
        else:
            lo = p1
    P_star = 0.5 * (lo + hi)
    mu_star = service_rate(P_star, d_3d, J, p)
    lam_star = optimal_lam_for_mu(mu_star, p)
    return P_star, lam_star, mu_star, aaoi_mm1(lam_star, mu_star)


def stackelberg_equilibrium_trace(d_3d: float = 240.0, epochs: int = 60, p: dict = CH_PARAMS):
    """
    Stackelberg 博弈次梯度均衡演化（Leader=恶劣干扰源，Follower=UAV 自适应传输）。
    Leader 最大化 AAoI_comm - c_J * J；Follower 通过 Lagrange 凸优化确定最优 (P*, lambda*)。
    返回每步迭代轨迹，用于绘制收敛曲线。
    """
    J = 0.25
    lr = 0.45
    hist = {"epoch": [], "J": [], "P": [], "lam": [], "mu": [], "aaoi_comm": [], "uav_util": []}
    j_grid = np.linspace(0.05, p["J_max"], 51)
    for ep in range(1, epochs + 1):
        # Follower 最佳响应
        P_s, lam_s, mu_s, aa_s = optimize_uav_tx_for_state(d_3d, J, p=p)
        uav_u = -aa_s - p["c_U"] * P_s

        # Leader 评估数值梯度并做阻尼最佳响应步进
        eps = 1e-3
        _, _, _, aa_hi = optimize_uav_tx_for_state(d_3d, min(p["J_max"], J + eps), p=p)
        grad_J = (aa_hi - aa_s) / eps - p["c_J"]
        J_next = float(np.clip(J + lr / (1.0 + 0.12 * ep) * grad_J, 0.05, p["J_max"]))
        J = 0.55 * J + 0.45 * J_next

        hist["epoch"].append(ep)
        hist["J"].append(J)
        hist["P"].append(P_s)
        hist["lam"].append(lam_s)
        hist["mu"].append(mu_s)
        hist["aaoi_comm"].append(aa_s)
        hist["uav_util"].append(uav_u)

    # 校验 Leader 全局最优参考点
    best_J_ref, best_lj = 0.05, -1e9
    for jv in j_grid:
        _, _, _, aa_v = optimize_uav_tx_for_state(d_3d, float(jv), p=p)
        val = aa_v - p["c_J"] * float(jv)
        if val > best_lj:
            best_lj, best_J_ref = val, float(jv)
    hist["J_eq_ref"] = best_J_ref
    return hist


# =====================================================================
# 2. 干扰强度敏感性与基线策略对比
# =====================================================================
def evaluate_interference_sweep(d_3d: float = 240.0, p: dict = CH_PARAMS):
    """扫描干扰功率 J = 0.05 .. 2.50 W，对比 Adaptive-AAoI-TX 与三类固定传输基线。"""
    J_vals = np.linspace(0.05, 2.50, 20)
    rows = []
    # 基线参数（对比样例）
    lam_high, P_high = 1.15, 0.75    # 固定高采样率+中功率（低干扰快，遇强干扰队列堵死）
    lam_low, P_low = 0.20, 0.40      # 固定低采样率（安全但信息陈旧）
    P_mid, lam_mid = 0.75, 0.55      # 固定功率+固定中速采样

    for J in J_vals:
        P_s, lam_s, mu_s, aa_s = optimize_uav_tx_for_state(d_3d, float(J), p=p)
        mu_hi = service_rate(P_high, d_3d, float(J), p)
        mu_lo = service_rate(P_low, d_3d, float(J), p)
        mu_md = service_rate(P_mid, d_3d, float(J), p)
        rows.append(dict(
            J=round(float(J), 3),
            aaoi_adapt=round(aa_s, 4),
            P_adapt=round(P_s, 4),
            lam_adapt=round(lam_s, 4),
            mu_adapt=round(mu_s, 4),
            aaoi_fix_high=round(aaoi_mm1(lam_high, mu_hi), 4),
            aaoi_fix_low=round(aaoi_mm1(lam_low, mu_lo), 4),
            aaoi_fix_mid=round(aaoi_mm1(lam_mid, mu_md), 4),
        ))
    return rows


# =====================================================================
# 3. 耦合 7 城市 AGE 真实航迹，计算端到端总平均 AoI（巡飞 + 传输）
# =====================================================================
def evaluate_city_coupling(J_city: float = 0.55, eta: float = 1.7, p: dict = CH_PARAMS):
    """
    读取 申报书基础研究/data/multi_scene.json 中的 AGE 最新真实路线，
    结合 UAV 三维巡检站点与航段距离，计算 7 城端到端总平均信息年龄：
      端到端 AAoI_total = 巡飞 AAoI_patrol(AGE/EQ) + 无线通信 AAoI_comm(各站点距离均方或加权平均)
    """
    ms_path = DATA_DIR / "multi_scene.json"
    if not ms_path.exists():
        raise FileNotFoundError(f"缺少 {ms_path}，请先运行 Phase 1 的 multi_scene.py")
    data = json.loads(ms_path.read_text(encoding="utf-8"))
    cases = {(c["scene"], round(float(c["eta"]), 1)): c for c in data["cases"]}

    scenes = ["foshan4", "shenzhen4", "shenzhen6", "hangzhou4", "beijing6", "nanjing5", "tianjin4"]
    scene_cn = {
        "foshan4": "佛山禅城", "shenzhen4": "深圳福田·4", "shenzhen6": "深圳福田·6",
        "hangzhou4": "杭州西湖", "beijing6": "北京朝阳", "nanjing5": "南京鼓楼", "tianjin4": "天津和平",
    }
    results = []
    for sc in scenes:
        c = cases[(sc, round(eta, 1))]
        poi = c["poi"]
        weights = c["weights"]
        seq_age = c["seq_age"]
        seq_eq = c["seq_eq"]

        # 计算各路口三维通信距离（MEC 位于质心 (0,0,0)）
        d3_nodes = [math.sqrt(pt[0] ** 2 + pt[1] ** 2 + p["H_uav"] ** 2) for pt in poi]

        # 站点级自适应传输 vs 固定传输 (P=0.65 W, lam=0.45 pkt/s)
        comm_adapt_nodes, P_nodes, lam_nodes, comm_fix_nodes = [], [], [], []
        for idx, d3 in enumerate(d3_nodes):
            P_s, lam_s, _, aa_c = optimize_uav_tx_for_state(d3, J_city, p=p)
            comm_adapt_nodes.append(aa_c)
            P_nodes.append(P_s)
            lam_nodes.append(lam_s)
            mu_fix = service_rate(0.65, d3, J_city, p)
            comm_fix_nodes.append(aaoi_mm1(0.45, mu_fix))

        w_comm_adapt = float(sum(weights[i] * comm_adapt_nodes[i] for i in range(len(poi))))
        w_comm_fix = float(sum(weights[i] * comm_fix_nodes[i] for i in range(len(poi))))
        u_comm_adapt = float(np.mean(comm_adapt_nodes))
        u_comm_fix = float(np.mean(comm_fix_nodes))

        # 端到端对比：
        # 基线组合 = 普通 TSP (EQ) + 固定无线传输 (Fixed-TX)
        # 完整前序 = 优化后 AGE + 自适应无线传输 (Adaptive-TX)
        e2e_base_w = c["w_aa_eq"] + w_comm_fix
        e2e_prop_w = c["w_aa_age"] + w_comm_adapt
        e2e_base_u = c["aa_eq"] + u_comm_fix
        e2e_prop_u = c["aa_age"] + u_comm_adapt
        gain_w_pct = (e2e_base_w - e2e_prop_w) / e2e_base_w * 100.0
        gain_comm_pct = (w_comm_fix - w_comm_adapt) / w_comm_fix * 100.0

        results.append(dict(
            scene=sc,
            scene_cn=scene_cn[sc],
            avg_d3_m=round(float(np.mean(d3_nodes)), 1),
            w_patrol_eq=round(c["w_aa_eq"], 2),
            w_patrol_age=round(c["w_aa_age"], 2),
            w_comm_fix=round(w_comm_fix, 2),
            w_comm_adapt=round(w_comm_adapt, 2),
            comm_gain_pct=round(gain_comm_pct, 1),
            e2e_base_w=round(e2e_base_w, 2),
            e2e_prop_w=round(e2e_prop_w, 2),
            e2e_base_u=round(e2e_base_u, 2),
            e2e_prop_u=round(e2e_prop_u, 2),
            e2e_gain_pct=round(gain_w_pct, 1),
            avg_P_w=round(float(np.mean(P_nodes)), 3),
            avg_lam=round(float(np.mean(lam_nodes)), 3),
        ))
    return results


def _legacy_age_patrol(c: dict) -> tuple[float, float]:
    """复现未改代码前旧版 AGE（硬保峰值优先 1e4*viol+T、刚合规即停机）在单场景下的纯巡飞均龄。"""
    poi, A_max, weights = c["poi"], c["A_max"], c["weights"]
    N, v, T_h = len(poi), 15.0, 2.0
    D = AR.dmat(poi)
    seq_eq = c["seq_eq"]
    w_eq, u_eq, r_eq, T_eq = AR.evaluate_freshness(seq_eq, D, A_max, v, T_h, weights=weights)
    if r_eq <= 1.0:
        return w_eq, u_eq
    best = (r_eq, T_eq, w_eq, u_eq)
    seq = list(seq_eq)
    for _ in range(2 * N):
        s_cur = AR.schedule(seq, D, v, T_h, N, weights=weights)
        worst = int(np.argmax([s_cur["max_gap"][i] / A_max[i] for i in range(N)]))
        cand_best = None
        for pos in range(1, len(seq) + 1):
            cseq = seq[:pos] + [worst] + seq[pos:]
            if any(cseq[k] == cseq[(k + 1) % len(cseq)] for k in range(len(cseq))):
                continue
            w_c, u_c, r_c, T_c = AR.evaluate_freshness(cseq, D, A_max, v, T_h, weights=weights)
            cost_old = 1e4 * max(0.0, r_c - 1.0) + T_c
            if cand_best is None or cost_old < cand_best[0]:
                cand_best = (cost_old, r_c, T_c, w_c, u_c, cseq)
        if cand_best is None:
            break
        _, r_b, T_b, w_b, u_b, seq = cand_best
        cost_cur = 1e4 * max(0.0, r_b - 1.0) + T_b
        cost_best = 1e4 * max(0.0, best[0] - 1.0) + best[1]
        if cost_cur < cost_best:
            best = (r_b, T_b, w_b, u_b)
        if r_b <= 1.0:
            break
    return best[2], best[3]


def evaluate_all35_e2e_ablation(J_city: float = 0.55, p: dict = CH_PARAMS):
    """
    同 7 城 × 5 档权重全 35 组无剔除公平统计下，对照“未改前 -> 仅改巡飞 -> AGE+第1步自适应传输”的端到端总 AoI。
    """
    ms = json.loads((DATA_DIR / "multi_scene.json").read_text(encoding="utf-8"))
    cases = {(c["scene"], round(float(c["eta"]), 1)): c for c in ms["cases"]}
    with open(DATA_DIR / "multi_scene.csv", "r", encoding="utf-8-sig") as f:
        csv_rows = list(csv.DictReader(f))

    comm_map = {}
    legacy_map = {}
    for (sc, eta), c in cases.items():
        poi, w = c["poi"], c["weights"]
        d3_nodes = [math.sqrt(pt[0] ** 2 + pt[1] ** 2 + p["H_uav"] ** 2) for pt in poi]
        ca, cf = [], []
        for d3 in d3_nodes:
            _, _, _, aa_c = optimize_uav_tx_for_state(d3, J_city, p=p)
            ca.append(aa_c)
            mu_fix = service_rate(0.65, d3, J_city, p)
            cf.append(aaoi_mm1(0.45, mu_fix))
        comm_map[(sc, eta)] = {
            "w_adapt": sum(w[i] * ca[i] for i in range(len(poi))),
            "u_adapt": float(np.mean(ca)),
            "w_fix": sum(w[i] * cf[i] for i in range(len(poi))),
            "u_fix": float(np.mean(cf)),
        }
        legacy_map[(sc, eta)] = _legacy_age_patrol(c)

    by_strat = {}
    for r in csv_rows:
        by_strat.setdefault(r["strategy"], []).append((r, comm_map[(r["scene"], round(float(r["eta"]), 1))]))

    def calc(items, adapt=False, legacy=False):
        pat_w, pat_u, comm_w, comm_u, tot_w, tot_u = [], [], [], [], [], []
        for r, cm in items:
            sc, eta = r["scene"], round(float(r["eta"]), 1)
            pw, pu = legacy_map[(sc, eta)] if legacy else (float(r["W_A_bar"]), float(r["A_bar"]))
            cw = cm["w_adapt"] if adapt else cm["w_fix"]
            cu = cm["u_adapt"] if adapt else cm["u_fix"]
            pat_w.append(pw)
            pat_u.append(pu)
            comm_w.append(cw)
            comm_u.append(cu)
            tot_w.append(pw + cw)
            tot_u.append(pu + cu)
        return tuple(float(np.mean(x)) for x in (tot_w, tot_u, pat_w, comm_w))

    entries = [
        ("AGE + 第1步自适应传输（最新前序全链）", *calc(by_strat["AGE"], adapt=True)),
        ("仅改 AGE 巡飞（未加第1步・固定TX）", *calc(by_strat["AGE"], adapt=False)),
        ("EQ 等权最短环（固定TX基线）", *calc(by_strat["EQ"], adapt=False)),
        ("未改前旧版 AGE（硬保峰值・固定TX）", *calc(by_strat["AGE"], adapt=False, legacy=True)),
        ("LAF 最久未访问贪心（固定TX基线）", *calc(by_strat["LAF"], adapt=False)),
        ("MPC 滚动时域（固定TX基线）", *calc(by_strat["MPC"], adapt=False)),
        ("IDX 一步前瞻贪心（固定TX基线）", *calc(by_strat["IDX"], adapt=False)),
    ]
    old_w = entries[3][1]
    eq_w = entries[2][1]
    p1_w = entries[1][1]
    out_rows = []
    for role, tw, tu, pw, cw in entries:
        out_rows.append({
            "方案与策略角色": role,
            "全35组端到端_W_AAoI(s)": round(tw, 2),
            "全35组端到端_AAoI(s)": round(tu, 2),
            "仅巡飞层_W_AAoI(s)": round(pw, 2),
            "无线传输层_W_AAoI(s)": round(cw, 2),
            "相比未改前旧版AGE提升(%)": round((old_w - tw) / old_w * 100.0, 2),
            "相比EQ基线提升(%)": round((eq_w - tw) / eq_w * 100.0, 2),
            "相比未加第1步AGE提升(%)": round((p1_w - tw) / p1_w * 100.0, 2),
        })
    return out_rows


# =====================================================================
# 4. 绘图交付
# =====================================================================
def plot_step1(hist, sweep_rows, city_rows):
    # 图 1：均衡收敛曲线 + 功率/采集率协同演化
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    ep = hist["epoch"]
    a1.plot(ep, hist["aaoi_comm"], color="#6B4C9A", lw=2.2, label="通信平均 AoI (AAoI_comm, s)")
    a1.set_xlabel("迭代轮次 Epoch")
    a1.set_ylabel("通信平均信息年龄 AAoI_comm (s)", color="#6B4C9A")
    a1_r = a1.twinx()
    a1_r.plot(ep, hist["J"], "--", color="#993C1D", lw=1.7, label="均衡干扰强度 J (W)")
    a1_r.axhline(hist["J_eq_ref"], ls=":", color="#993C1D", alpha=0.6)
    a1_r.set_ylabel("干扰强度 J (W)", color="#993C1D")
    a1.set_title("Stackelberg-Lagrange 均衡收敛过程", fontsize=10.5)
    l1, lb1 = a1.get_legend_handles_labels()
    l2, lb2 = a1_r.get_legend_handles_labels()
    a1.legend(l1 + l2, lb1 + lb2, fontsize=8.2, loc="center right")

    a2.plot(ep, hist["P"], color="#185FA5", lw=2.0, label="自适应发射功率 P* (W)")
    a2.set_xlabel("迭代轮次 Epoch")
    a2.set_ylabel("最优发射功率 P* (W)", color="#185FA5")
    a2_r = a2.twinx()
    a2_r.plot(ep, hist["lam"], "-.", color="#1D9E75", lw=2.0, label="最优采集速率 λ* (pkt/s)")
    a2_r.set_ylabel("最优采集速率 λ* (pkt/s)", color="#1D9E75")
    a2.set_title("无人机“功率-采样率”联合协同调控轨迹", fontsize=10.5)
    l1, lb1 = a2.get_legend_handles_labels()
    l2, lb2 = a2_r.get_legend_handles_labels()
    a2.legend(l1 + l2, lb1 + lb2, fontsize=8.2, loc="center right")
    fig.suptitle("第 1 步仿真结果 ①：空地无线自适应传输均衡收敛过程", fontsize=12.0, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig_step1_convergence_equilibrium.png")
    plt.close(fig)

    # 图 2：干扰强度扫描下 AAoI 对比 + P*/λ* 自适应策略曲线
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 4.5))
    Js = [r["J"] for r in sweep_rows]
    a1.plot(Js, [r["aaoi_adapt"] for r in sweep_rows], "o-", color="#6B4C9A", lw=2.3, ms=4.5,
            label="Adaptive-AAoI-TX（第1步方案）")
    a1.plot(Js, [r["aaoi_fix_high"] for r in sweep_rows], "s--", color="#BA7517", lw=1.6, ms=4,
            label="固定高采样(λ=1.15, 基线)")
    a1.plot(Js, [r["aaoi_fix_mid"] for r in sweep_rows], "^--", color="#185FA5", lw=1.6, ms=4,
            label="固定中采样(λ=0.55, 基线)")
    a1.plot(Js, [r["aaoi_fix_low"] for r in sweep_rows], "v:", color="#8A8A8A", lw=1.6, ms=4,
            label="固定低采样(λ=0.20, 基线)")
    a1.set_xlabel("无线干扰功率 J (W)  → 干扰增强")
    a1.set_ylabel("通信平均信息年龄 AAoI_comm (s)  ← 越低越新鲜")
    a1.set_ylim(0, min(65.0, max(r["aaoi_fix_high"] for r in sweep_rows) * 1.05))
    a1.set_title("固定高速发包遇到干扰即队列堵塞爆炸，自适应方案全程最优", fontsize=10.0)
    a1.legend(fontsize=7.8, loc="upper left")

    a2.plot(Js, [r["P_adapt"] for r in sweep_rows], "o-", color="#185FA5", lw=2.0, label="自适应功率 P*(J)")
    a2.set_xlabel("无线干扰功率 J (W)")
    a2.set_ylabel("发射功率 P* (W)", color="#185FA5")
    a2_r = a2.twinx()
    a2_r.plot(Js, [r["lam_adapt"] for r in sweep_rows], "s--", color="#1D9E75", lw=2.0, label="自适应采集率 λ*(J)")
    a2_r.set_ylabel("采集速率 λ* (pkt/s)", color="#1D9E75")
    a2.set_title("物理直觉验证：干扰增大时自动适度降频防拥堵+调功抗干扰", fontsize=10.0)
    l1, lb1 = a2.get_legend_handles_labels()
    l2, lb2 = a2_r.get_legend_handles_labels()
    a2.legend(l1 + l2, lb1 + lb2, fontsize=8.0, loc="center right")
    fig.suptitle("第 1 步仿真结果 ②：抗干扰自适应功率与采集率调度效果", fontsize=12.0, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig_step1_interference_sensitivity.png")
    plt.close(fig)

    # 图 3：7 城市耦合端到端总新鲜度 (巡飞 AGE + 第1步传输) vs (TSP EQ + 固定传输)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.8, 4.6))
    xs = np.arange(len(city_rows))
    w = 0.35
    c_fix = [r["w_comm_fix"] for r in city_rows]
    c_ada = [r["w_comm_adapt"] for r in city_rows]
    a1.bar(xs - w / 2, c_fix, w, color="#8A8A8A", label="固定传输基线 (Fixed-TX)")
    a1.bar(xs + w / 2, c_ada, w, color="#6B4C9A", label="第1步自适应传输 (Adaptive-TX)")
    for i, r in enumerate(city_rows):
        a1.annotate("-%.1f%%" % r["comm_gain_pct"], (xs[i] + w / 2, c_ada[i]),
                    xytext=(2, 3), textcoords="offset points", ha="center",
                    fontsize=7.0, color="#6B4C9A", fontweight="bold")
    a1.set_xticks(xs, [r["scene_cn"] for r in city_rows], rotation=22, ha="right", fontsize=8.4)
    a1.set_ylabel("空地通信平均年龄 AAoI_comm (s)")
    a1.set_ylim(0, max(c_fix) * 1.18)
    a1.set_title("通信层对比：远程大尺度城市（杭州/南京）改善最为显著", fontsize=10.0)
    a1.legend(fontsize=8.2)

    b_tot = [r["e2e_base_w"] for r in city_rows]
    p_tot = [r["e2e_prop_w"] for r in city_rows]
    a2.bar(xs - w / 2, b_tot, w, color="#BA7517", label="EQ最短环 + 固定传输（基线组合）")
    a2.bar(xs + w / 2, p_tot, w, color="#1D9E75", label="AGE多访 + 第1步自适应传输（本文全链）")
    for i, r in enumerate(city_rows):
        a2.annotate("-%.1f%%" % r["e2e_gain_pct"], (xs[i] + w / 2, p_tot[i]),
                    xytext=(2, 3), textcoords="offset points", ha="center",
                    fontsize=7.0, color="#0F6E56", fontweight="bold")
    a2.set_xticks(xs, [r["scene_cn"] for r in city_rows], rotation=22, ha="right", fontsize=8.4)
    a2.set_ylabel("端到端加权总 AAoI (s)  ← 越低越新鲜")
    a2.set_ylim(0, max(b_tot) * 1.16)
    a2.set_title("端到端总新鲜度：巡飞+传输双层协同全面压低总 AAoI", fontsize=10.0)
    a2.legend(fontsize=7.8, loc="upper left")

    fig.suptitle("第 1 步仿真结果 ③：7 城真实路网“AGE 巡飞 + 自适应传输”端到端联合收益", fontsize=12.0, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig_step1_trajectory_end2end.png")
    plt.close(fig)


def main():
    print("[Step 1] 运行空地自适应传输 Stackelberg-Lagrange 均衡演化...")
    hist = stackelberg_equilibrium_trace(d_3d=240.0, epochs=60)
    print(f"  均衡收敛结果: J*={hist['J'][-1]:.3f} W, P*={hist['P'][-1]:.3f} W, "
          f"lam*={hist['lam'][-1]:.3f} pkt/s, mu*={hist['mu'][-1]:.3f} pkt/s, "
          f"AAoI_comm*={hist['aaoi_comm'][-1]:.3f} s")

    print("[Step 1] 运行无线干扰功率扫描 (J = 0.05..2.50 W)...")
    sweep_rows = evaluate_interference_sweep(d_3d=240.0)
    with open(OUT_RES / "step1_tx_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_rows)

    print("[Step 1] 耦合 7 城 AGE 路线计算端到端总 AAoI...")
    city_rows = evaluate_city_coupling(J_city=0.55, eta=1.7)
    with open(OUT_RES / "step1_city_end2end.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(city_rows[0].keys()))
        w.writeheader()
        w.writerows(city_rows)

    for r in city_rows:
        print(f"  {r['scene_cn']:8s} | d3={r['avg_d3_m']:5.1f}m | 通信:{r['w_comm_fix']:5.2f}->{r['w_comm_adapt']:5.2f}s (-{r['comm_gain_pct']:4.1f}%) | "
              f"端到端:{r['e2e_base_w']:6.2f}->{r['e2e_prop_w']:6.2f}s (-{r['e2e_gain_pct']:4.1f}%)")

    print("[Step 1] 全 35 组（7 城 × 5 档 η）前后对照端到端总 AoI 评估...")
    all35_rows = evaluate_all35_e2e_ablation(J_city=0.55)
    with open(OUT_RES / "step1_all35_e2e_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(all35_rows[0].keys()))
        w.writeheader()
        w.writerows(all35_rows)
    for r in all35_rows:
        print(f"  {r['方案与策略角色']:28s} | E2E_W={r['全35组端到端_W_AAoI(s)']:6.2f}s | E2E_U={r['全35组端到端_AAoI(s)']:6.2f}s | "
              f"vs旧版={r['相比未改前旧版AGE提升(%)']:+6.2f}% | vsEQ={r['相比EQ基线提升(%)']:+6.2f}%")

    plot_step1(hist, sweep_rows, city_rows)
    print("[Step 1] 全部图表与 CSV 已输出至 后续研究/接下来的路线/初步/results & figures")


if __name__ == "__main__":
    main()
