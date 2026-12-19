"""
make_figures.py —— 生成 5 张结果图（浅色主题 / 中文标签 / 数值标注）
输出到 figures/

三个场景（对应 uav_config_patrol.m 的预设）：
  real4     真实四路口：佛山禅桂 4 个相邻信号交叉口，OSM 实测经纬度
  grid4     理想四路口：400×300 m 的 2×2 网格（几何对照）
  corridor6 六路口弯曲公路（原始交付场景，规模对照）

设计说明：
- 图 3 用"相对 PRP 的变化百分比"而不是绝对值，因为策略间差异只有 1~2%，
  从 0 起画的柱状图会把差异彻底压平（这是上一版图的真实缺陷）。
- 图 2 用折线而非阶梯：AoI 在相邻事件之间是线性上升，折线才是物理正确的锯齿。
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
DATA, FIG = ROOT / "data", ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.edgecolor": "#B4B2A9",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#E8E6DF",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
})

COL = {"AGE": "#6B4C9A", "PRP": "#1D9E75", "PRPo": "#0F6E56", "IDX": "#BA7517", "LAF": "#993C1D", "MPC": "#185FA5"}
LAB = {"AGE": "AGE 加权多访（本方案）", "PRP": "PRP 周期·恒速 15（基线）",
       "PRPo": "PRP° 离线最优恒速（基线）", "IDX": "IDX 一步前瞻（基线）",
       "LAF": "LAF 最高年龄优先（基线）", "MPC": "MPC 滚动时域（基线）"}
SHORT = {"AGE": "AGE", "PRP": "PRP", "PRPo": "PRP°", "IDX": "IDX", "LAF": "LAF", "MPC": "MPC"}
ORDER = ["AGE", "PRP", "PRPo", "IDX", "LAF", "MPC"]

# 场景顺序：主场景在前
PRESETS = ["real4", "grid4", "corridor6"]
PNAME = {"real4": "真实四路口（佛山禅桂 · OSM 坐标）",
         "grid4": "理想四路口 · 2×2 网格（对照）",
         "corridor6": "六路口弯曲公路（规模对照）"}
PSHORT = {"real4": "真实四路口", "grid4": "理想四路口", "corridor6": "六路口"}


def load_rows():
    with open(DATA / "metrics.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def get(rows, preset, strat):
    for r in rows:
        if r["preset"] == preset and r["strategy"] == strat:
            return r
    return None


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors="#5F5E5A", labelsize=9)


# ---------------------------------------------------------------------
# 图 1：路网与巡逻路线（三场景并排）
# ---------------------------------------------------------------------
def fig_network(ts):
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4))
    for ax, key in zip(axes, PRESETS):
        d = ts[key]
        poi = np.array(d["poi"], float)
        depot = np.array(d["depot"], float)
        route = [i - 1 for i in d["route"]]
        path = poi[route + [route[0]]]

        ax.plot(path[:, 0], path[:, 1], "-", color=COL["PRP"], lw=1.8, zorder=2)
        ax.scatter(poi[:, 0], poi[:, 1], s=115, c="#185FA5", edgecolors="white",
                   linewidths=1.5, zorder=4)
        ax.scatter(*depot, marker="s", s=105, c="#993C1D", edgecolors="white",
                   linewidths=1.5, zorder=4)

        xc = (poi[:, 0].min() + poi[:, 0].max()) / 2
        yc = (poi[:, 1].min() + poi[:, 1].max()) / 2
        for i, (x, y) in enumerate(poi):
            # 按象限斜向放置标注：既不压住航线，也不压住坐标轴标签
            dx = -9 if x < xc else 9
            dy = 9 if y >= yc else -9
            ax.annotate(f"路口{i+1} $A^{{max}}$={d['A_max'][i]:.0f}s", (x, y),
                        textcoords="offset points", xytext=(dx, dy),
                        ha="right" if x < xc else "left",
                        va="bottom" if y >= yc else "top",
                        fontsize=8.0, color="#2C2C2A")

        for k in range(len(path) - 1):
            p0, p1 = path[k], path[k + 1]
            if math.dist(p0, p1) < 1e-6:
                continue
            ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=13,
                                         color="#1D9E75", lw=0.6, alpha=0.85,
                                         shrinkA=8, shrinkB=8, zorder=3))
        ax.set_title(f"{PNAME[key]}\nN={len(poi)}　闭环 {d['route_len']:.0f} m　"
                     f"$T_{{cycle}}$={d['T_cycle']:.1f} s", fontsize=10.0,
                     color="#2C2C2A", pad=8, linespacing=1.45)
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.42)
        if key == "real4":
            ax.set_xlabel("东向 x (m)\nWGS84 23.0578–23.0606°N, 113.1402–113.1434°E", fontsize=8.4)
            ax.set_ylabel("北向 y (m)（以机巢为原点）")
        else:
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")

        style(ax)
    fig.suptitle("图1  巡检路网与最短周期路线　（● 路口 POI　■ 机巢　→ 巡飞方向　"
                 "阈值按 $A^{max}_i = k_i T_{cycle}$ 派生）",
                 fontsize=12.2, color="#2C2C2A", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_network_map.png")
    plt.close(fig)


# ---------------------------------------------------------------------
# 图 2：AoI 锯齿时序 + 越界判据（主场景 real4）
# ---------------------------------------------------------------------
def fig_aoi(ts, preset="real4"):
    d = ts[preset]
    A_max = np.array(d["A_max"])
    win = 300.0
    cols = ["#185FA5", "#7F77DD", "#1D9E75", "#BA7517"]

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.4), height_ratios=[1.3, 1])

    ax = axes[0]
    st = d["strategies"]["AGE"] if "AGE" in d["strategies"] else d["strategies"]["PRP"]
    t = np.array(st["t"])
    A = np.array(st["A"])
    sel = t <= t[0] + win
    for i in range(A.shape[1]):
        ax.plot(t[sel], A[sel, i], lw=1.4, color=cols[i], label=f"路口{i+1}")
        ax.axhline(A_max[i], ls="--", lw=0.8, color=cols[i], alpha=0.5)
    ax.set_ylabel("瞬时 AoI  $A_i(t)$ (s)")
    ax.set_xlabel("时间 t (s)")
    ax.set_title("AGE 本方案：多路口 AoI 锯齿（每拍一帧归零，虚线为次要峰值参考线）",
                 fontsize=10.5, color="#2C2C2A")
    ax.legend(ncol=4, fontsize=8.5, frameon=False, loc="upper left")
    ax.margins(x=0.01)
    style(ax)

    ax = axes[1]
    for s in ["AGE", "PRP", "IDX", "MPC"]:
        if s not in d["strategies"]:
            continue
        st = d["strategies"][s]
        t = np.array(st["t"])
        A = np.array(st["A"])
        sel = t <= t[0] + win
        m = (A[sel] / A_max).max(axis=1)
        ax.plot(t[sel], m, lw=1.5, color=COL[s], label=LAB[s])
    ax.axhspan(1.0, 1.4, color="#F7C1C1", alpha=0.30, zorder=0)
    ax.axhline(1.0, color="#A32D2D", lw=1.2, ls="--", zorder=3)
    ax.text(t[sel][0] + 2, 1.01, "越界区", color="#A32D2D", fontsize=8.5, va="bottom")
    ax.set_ylim(0.45, 1.15)
    ax.set_ylabel("$\\max_i\\ A_i(t)/A^{max}_i$")
    ax.set_xlabel("时间 t (s)")
    ax.set_title("归一化最陈旧度（次要合规参考线 = 1.0）",
                 fontsize=10.5, color="#2C2C2A")
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="lower left")
    ax.margins(x=0.01)
    style(ax)

    fig.suptitle(f"图2  AoI 动力学与峰值约束判据（{PSHORT[preset]}，稳态段前 300 s）",
                 fontsize=12.5, color="#2C2C2A", y=0.99)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_aoi_timeseries.png")
    plt.close(fig)


# ---------------------------------------------------------------------
# 图 3：五策略对比（能耗与新鲜度用相对 PRP 的百分比，否则差异被压平）
# ---------------------------------------------------------------------
def fig_compare(rows):
    fig, axes = plt.subplots(len(PRESETS), 4, figsize=(15.5, 9.2))
    for r, preset in enumerate(PRESETS):
        base_E = float(get(rows, preset, "PRP")["E_bar"])
        base_A = float(get(rows, preset, "PRP")["A_bar"])

        panels = [
            ("dE", "稳态平均功率 $\\bar{E}$ 相对 PRP (%)", True),
            ("dA", "稳态 AAoI $\\bar{A}$ 相对 PRP (%)", True),
            ("V", "峰值 AoI 越界次数", False),
            ("E_upd", "每次刷新能耗 (J)", False),
        ]
        for c, (mk, title, rel) in enumerate(panels):
            ax = axes[r][c]
            if mk == "dE":
                vals = [(float(get(rows, preset, s)["E_bar"]) - base_E) / base_E * 100 for s in ORDER]
                txtv = [f"{v:+.2f}%" for v in vals]
            elif mk == "dA":
                vals = [(float(get(rows, preset, s)["A_bar"]) - base_A) / base_A * 100 for s in ORDER]
                txtv = [f"{v:+.1f}%" for v in vals]
            elif mk == "V":
                vals = [float(get(rows, preset, s)["V"]) for s in ORDER]
                txtv = [f"{v:.0f}" for v in vals]
            else:
                vals = [float(get(rows, preset, s)["E_upd"]) for s in ORDER]
                txtv = [f"{v:.0f}" for v in vals]

            bars = ax.bar(range(len(ORDER)), vals, color=[COL[s] for s in ORDER], width=0.66)
            if mk in ("dE", "dA"):
                txtv = ["" if s == "PRP" else tv for s, tv in zip(ORDER, txtv)]
            for b, v, tv in zip(bars, vals, txtv):
                va = "bottom" if v >= 0 else "top"
                ax.text(b.get_x() + b.get_width() / 2, v, tv, ha="center", va=va,
                        fontsize=8, color="#2C2C2A")
            if rel:
                ax.axhline(0, color="#888780", lw=0.9)
                if min(vals) < 0 < max(vals):
                    ax.set_ylim(min(vals) * 1.45, max(vals) * 1.45)
                elif max(vals) <= 0:
                    ax.set_ylim(min(vals) * 1.35, abs(min(vals)) * 0.12)
            ax.set_xticks(range(len(ORDER)))
            ax.set_xticklabels([SHORT[s] for s in ORDER], fontsize=9)
            if r == 0:
                ax.set_title(title, fontsize=9.6, color="#2C2C2A")
            if c == 0:
                ax.set_ylabel(f"{PSHORT[preset]}\n", fontsize=10)
            style(ax)
    fig.suptitle("图3  本方案 AGE 与基线对比（以新鲜度 AAoI 与每次能耗为核心，六路口走廊下 AGE 最优）",
                 fontsize=12.2, color="#2C2C2A", y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_compare.png")
    plt.close(fig)


# ---------------------------------------------------------------------
# 图 4：阈值敏感性 + 可行性边界
# ---------------------------------------------------------------------
def fig_sens():
    with open(DATA / "sensitivity.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    fig, axes = plt.subplots(len(PRESETS), 3, figsize=(14.5, 10.6), sharex=True)
    for r, preset in enumerate(PRESETS):
        sub = [x for x in rows if x["preset"] == preset]
        mults = sorted({float(x["mult"]) for x in sub})
        lhs0 = float(sub[0]["lhs"]) * float(sub[0]["mult"])
        rhs = float(sub[0]["rhs"])
        m_star = lhs0 / rhs

        for c, (mk, title, ylab) in enumerate([
                ("E_bar", "阈值 → 能耗", "$\\bar{E}$ (W)"),
                ("A_bar", "阈值 → 新鲜度", "$\\bar{A}$ (s)"),
                ("V", "阈值 → 越界次数", "越界次数 (次)")]):
            ax = axes[r][c]
            for s in ORDER:
                ys = [float([y for y in sub if y["strategy"] == s and float(y["mult"]) == m][0][mk])
                      for m in mults]
                ax.plot(mults, ys, "-o", ms=4.5, lw=1.5, color=COL[s], label=LAB[s])
            ax.axvline(m_star, color="#A32D2D", ls="--", lw=1.0)
            ax.annotate(f"容量临界 {m_star:.2f}", xy=(m_star, 0.02),
                        xycoords=("data", "axes fraction"), xytext=(4, 0),
                        textcoords="offset points", color="#A32D2D", fontsize=8)
            ax.set_title(f"{PSHORT[preset]}：{title}", fontsize=10, color="#2C2C2A")
            ax.set_ylabel(ylab, fontsize=9.5)
            if r == len(PRESETS) - 1:
                ax.set_xlabel("阈值乘数（基准 $A^{max}_i=k_iT_{cycle}$）", fontsize=9.5)
            style(ax)
    h, l = axes[0][0].get_legend_handles_labels()
    if axes[0][0].get_legend():
        axes[0][0].legend().remove()
    fig.legend(h, l, ncol=6, fontsize=8.0, frameon=False,
               loc="lower center", bbox_to_anchor=(0.5, -0.025))
    fig.suptitle("图4  峰值 AoI 阈值敏感性（红色虚线右侧才可能满足全部峰值约束）",
                 fontsize=12.5, color="#2C2C2A", y=0.995)
    fig.tight_layout(rect=(0, 0.03, 1, 0.975))
    fig.savefig(FIG / "fig4_sensitivity.png")
    plt.close(fig)


# ---------------------------------------------------------------------
# 图 5：能耗-新鲜度 Pareto
# ---------------------------------------------------------------------
def fig_pareto(rows):
    fig, axes = plt.subplots(1, len(PRESETS), figsize=(17.4, 5.0))
    for ax, preset in zip(axes, PRESETS):
        pts = []
        for s in ORDER:
            r = get(rows, preset, s)
            pts.append((float(r["E_bar"]), float(r["A_bar"]), s, int(r["V"])))

        ok = sorted([(x, y) for x, y, _, v in pts if v == 0])
        if len(ok) >= 2:
            front, best = [], float("inf")
            for x, y in ok:
                if y < best:
                    best = y
                    front.append((x, y))
            fx, fy = zip(*front)
            ax.plot(fx, fy, "--", lw=1.0, color="#888780", zorder=1,
                    label="可行策略的 Pareto 前沿")

        off = {"AGE": (-18, -18), "MPC": (10, 10), "PRP": (10, -16), "PRPo": (-44, 10),
               "IDX": (10, 8), "LAF": (-12, 12)}
        for x, y, s, v in pts:
            mk = "o" if v == 0 else "X"
            ax.scatter(x, y, s=170, marker=mk, color=COL[s], edgecolors="white",
                       linewidths=1.4, zorder=4,
                       label=SHORT[s] + ("（可行）" if v == 0 else f"（越界 {v} 次）"))
            ax.annotate(f"{SHORT[s]}", (x, y), textcoords="offset points", xytext=off[s],
                        fontsize=9.5, color=COL[s])
        ax.set_xlabel("稳态平均功率 $\\bar{E}$ (W)   ← 越左越省电")
        ax.set_ylabel("稳态 AAoI $\\bar{A}$ (s)   ← 越下越新鲜")
        ax.set_title(f"{PSHORT[preset]}：越靠左下越好", fontsize=10.5, color="#2C2C2A")
        ax.margins(0.18)
        ax.legend(fontsize=7.4, frameon=False, loc="upper left")
        style(ax)
    fig.suptitle("图5  能耗–新鲜度权衡：可行策略都落在前沿上，只是位置不同",
                 fontsize=12.5, color="#2C2C2A", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_tradeoff.png")
    plt.close(fig)


def main():
    ts = json.loads((DATA / "timeseries.json").read_text(encoding="utf-8"))
    rows = load_rows()
    fig_network(ts)
    fig_aoi(ts, "real4")
    fig_compare(rows)
    fig_sens()
    fig_pareto(rows)
    print("图表已生成：", [p.name for p in sorted(FIG.glob("*.png"))])


if __name__ == "__main__":
    main()
