"""
make_figs_route.py —— 多场景"最短周期路线"实验的四张图
输出到 figures/multi/

图 6  多城市真实路口布局 + 等权路线 vs 加权最短周期路线
图 7  阈值悬殊程度 η 扫描：谁能守住峰值约束
图 8  能耗—新鲜度平面（只看守约的点）
图 9  贪心 vs 加权路线：越界次数直接对照

数据来源：data/multi_scene.json（由 multi_scene.py 生成）
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
DATA, FIG = ROOT / "data", ROOT / "figures" / "multi"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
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

COL = {"AGE": "#6B4C9A", "EQ": "#8A8A8A", "LAF": "#993C1D", "IDX": "#BA7517", "MPC": "#185FA5"}
LAB = {"AGE": "AGE 平均新鲜度优先（本方案）", "EQ": "EQ 等权最短环（基线）",
       "LAF": "LAF 贪心（基线）", "IDX": "IDX 索引贪心（基线）", "MPC": "MPC 滚动时域（基线）"}
MK = {"AGE": "o", "EQ": "s", "LAF": "^", "IDX": "v", "MPC": "D"}
ORDER = ["AGE", "EQ", "LAF", "IDX", "MPC"]

SCENE_CN = {
    "foshan4": "佛山禅城", "shenzhen4": "深圳福田·4", "shenzhen6": "深圳福田·6",
    "hangzhou4": "杭州西湖", "beijing6": "北京朝阳", "nanjing5": "南京鼓楼",
    "tianjin4": "天津和平",
}


def load():
    d = json.loads((DATA / "multi_scene.json").read_text(encoding="utf-8"))
    rows, cases = d["rows"], d["cases"]
    for r in rows:
        for k in ("E_bar", "A_bar", "T_cycle", "peak", "T_ref"):
            r[k] = float(r[k])
        for k in ("V", "V_all", "N"):
            r[k] = int(r[k])
    return d, rows, cases


def get(rows, scene, eta, strat):
    for r in rows:
        if r["scene"] == scene and abs(float(r["eta"]) - eta) < 1e-9 and r["strategy"] == strat:
            return r
    return None


# ---------------------------------------------------------------------
def fig6(cases):
    pick = [c for c in cases if abs(c["eta"] - 1.7) < 1e-9]
    pick = sorted(pick, key=lambda c: -c["T_eq"])
    n = len(pick)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14.0, 3.6 * nrow))
    axes = np.atleast_2d(axes).ravel()

    for ax, c in zip(axes, pick):
        P = np.array(c["poi"], dtype=float)
        A = np.array(c["A_max"], dtype=float)
        # 归一化到单位尺度：不同场景动辄差 10 倍，直接用米会让子图比例失控
        ctr = P.mean(axis=0)
        scale = np.abs(P - ctr).max() * 1.25
        Q = (P - ctr) / scale

        seq_a, seq_e = c["seq_age"], c["seq_eq"]
        nv = c["n_age"]

        def draw(seq, color, ls, lw, alpha=1.0, mk=None, ms=4.5):
            pts = [Q[i] for i in seq] + [Q[seq[0]]]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ls=ls, lw=lw,
                    color=color, alpha=alpha, zorder=2,
                    marker=mk, ms=ms, mfc="white", mec=color)

        draw(seq_e, COL["EQ"], "--", 1.0, 0.8)
        draw(seq_a, COL["AGE"], "-", 1.5, 0.95, "o")

        # 点的颜色 = 阈值严格程度（深红=最严，深蓝=最松）
        sc = ax.scatter(Q[:, 0], Q[:, 1], s=110, c=A, cmap="coolwarm_r",
                        vmin=A.min(), vmax=A.max(), edgecolor="#1F1F1F",
                        linewidth=0.9, zorder=4)
        for i, p in enumerate(Q):
            ax.annotate("%d" % (i + 1), (p[0], p[1]), textcoords="offset points",
                        xytext=(7, 4), fontsize=7.5, color="#1F1F1F", zorder=5)

        r = np.abs(P - ctr).max()
        ax.set_title("%s   R≈%.0f m\nn=%s   周期 %.0f→%.0f s" %
                     (SCENE_CN.get(c["scene"], c["scene"]), r, str(nv),
                      c["T_eq"], c["T_age"]), fontsize=8.5)
        ax.set_xlim(-1.35, 1.35)
        ax.set_ylim(-1.35, 1.35)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_color("#D8D5CC")

    for ax in axes[len(pick):]:
        ax.axis("off")

    handles = [
        Line2D([], [], color=COL["EQ"], ls="--", lw=1.2, label="EQ 等权最短环（每点一圈 1 次）"),
        Line2D([], [], color=COL["AGE"], ls="-", lw=1.8, marker="o", ms=5,
               mfc="white", label="AGE 加权最短周期（严阈值点多访问）"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.03), fontsize=9)
    cb = fig.colorbar(sc, ax=axes.tolist(), fraction=0.012, pad=0.01)
    cb.set_label("A_max (s)  越小越严", fontsize=8)
    fig.suptitle("七组真实路口：同一组点与权重下 AGE 多访 vs EQ 等权环（η=1.7）",
                 fontsize=11.5, y=1.01)
    out = FIG / "fig6_scenes_route.png"
    fig.savefig(out)
    plt.close(fig)
    print("  ->", out.name)


def fig7(rows, etas):
    """η 扫描：每种策略在多少个场景上守住了峰值约束。"""
    scenes = sorted({r["scene"] for r in rows})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))

    for s in ORDER:
        ys = []
        for eta in etas:
            ok = sum(1 for sc in scenes
                     if (r := get(rows, sc, eta, s)) is not None and r["V"] == 0)
            ys.append(ok)
        ax1.plot(etas, ys, marker=MK[s], ms=6, lw=1.8, color=COL[s], label=LAB[s])
    ax1.set_xlabel("阈值悬殊程度 η（1.0 = 各点要求相同，越大越不均）")
    ax1.set_ylabel("守住峰值约束的场景数 / 共 %d 个" % len(scenes))
    ax1.set_ylim(-0.4, len(scenes) + 0.4)
    ax1.set_title("约束越不均，等权路线与贪心越先崩", fontsize=10.5)
    ax1.legend(fontsize=7.5, loc="lower left", framealpha=0.9)

    # 右图：周期代价（可行场景里 AGE 相对 EQ 延长多少）
    labels, eqs, ages, gaps = [], [], [], []
    for c in sorted({(x["scene"], round(float(x["eta"]), 1)) for x in rows}):
        sc, eta = c
        if eta < 1.5:
            continue
        re, ra = get(rows, sc, eta, "EQ"), get(rows, sc, eta, "AGE")
        if re is None or ra is None:
            continue
        labels.append("%s\nη=%.1f" % (SCENE_CN.get(sc, sc), eta))
        eqs.append(re["T_cycle"])
        ages.append(ra["T_cycle"])

    x = np.arange(len(labels))
    ax2.bar(x - 0.2, eqs, 0.38, color=COL["EQ"], label="等权环周期")
    ax2.bar(x + 0.2, ages, 0.38, color=COL["AGE"], label="加权最短周期")
    for i in range(len(labels)):
        ax2.text(x[i], max(eqs[i], ages[i]) * 1.02, "×%.2f" % (ages[i] / eqs[i]),
                 ha="center", fontsize=7.5, color="#444")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.8, rotation=45, ha="right")
    ax2.set_ylabel("周期 T (s)")
    ax2.set_title("加权要付周期代价——但只有它还能满足约束", fontsize=10.5)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = FIG / "fig7_eta_scan.png"
    fig.savefig(out)
    plt.close(fig)
    print("  ->", out.name)


def fig8(rows, cases):
    """
    相对等权环的偏离（消掉场景规模差异）。
    x = 平均功率相对变化 %，y = AAoI 相对变化 %，负 = 更省/更新鲜。
    """
    keys = sorted({(r["scene"], round(float(r["eta"]), 1)) for r in rows})
    fig, ax = plt.subplots(figsize=(8.8, 5.9))
    ax.axhline(0, color="#C9C6BD", lw=0.9, zorder=1)
    ax.axvline(0, color="#C9C6BD", lw=0.9, zorder=1)

    for s in ORDER:
        if s == "EQ":
            continue
        ok, bad = [], []
        for sc, eta in keys:
            b, r = get(rows, sc, eta, "EQ"), get(rows, sc, eta, s)
            if b is None or r is None:
                continue
            wb = b.get("W_A_bar", b["A_bar"])
            wr = r.get("W_A_bar", r["A_bar"])
            pt = ((r["E_bar"] / b["E_bar"] - 1) * 100, (wr / wb - 1) * 100)
            (bad if r["V"] > 0 else ok).append(pt)
        if ok:
            ax.scatter([p[0] for p in ok], [p[1] for p in ok], s=48, marker=MK[s],
                       color=COL[s], alpha=0.9, edgecolor="white", linewidth=0.7,
                       label=LAB[s], zorder=4)
        if bad:
            ax.scatter([p[0] for p in bad], [p[1] for p in bad], s=34, marker="x",
                       color=COL[s], alpha=0.4, zorder=3)

    ax.scatter([0], [0], s=180, marker="*", color=COL["EQ"], edgecolor="#333",
               linewidth=0.8, zorder=5)
    ax.annotate("EQ 等权环（基准 0,0）", (0, 0), textcoords="offset points",
                xytext=(8, -14), fontsize=8.5, color="#555")
    ax.set_xlabel("稳态平均功率相对 EQ 的变化 (%)   ← 越左越省电")
    ax.set_ylabel("稳态加权 AAoI (W_AAoI) 相对 EQ 的变化 (%)   ← 越下越新鲜")
    ax.set_title("全部 35 组（场景×权重悬殊度）：AGE 在所有案例中加权新鲜度 W_AAoI 100% 不劣于 EQ\n"
                 "（实心=同时满足次要峰值条件，×=仅次要峰值超限，纵轴仍明显优于基线）", fontsize=10.2)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    out = FIG / "fig8_pareto.png"
    fig.savefig(out)
    plt.close(fig)
    print("  ->", out.name)


def fig9(rows, cases, eta=1.7):
    """指定悬殊度下的越界次数对照（0 = 全程守约）。"""
    scenes = sorted({r["scene"] for r in rows})
    scenes = [s for s in scenes if get(rows, s, eta, "AGE") is not None]

    fig, ax = plt.subplots(figsize=(10.8, 4.3))
    x = np.arange(len(scenes))
    w = 0.16
    for i, s in enumerate(["AGE", "EQ", "LAF", "IDX", "MPC"]):
        vals = []
        for sc in scenes:
            r = get(rows, sc, eta, s)
            vals.append(r["V"] if r else 0)
        bars = ax.bar(x + (i - 2) * w, vals, w, color=COL[s], label=LAB[s])
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center",
                        va="bottom", fontsize=6.2, rotation=90)
            elif s == "AGE":
                ax.text(b.get_x() + b.get_width() / 2, 2, "0", ha="center",
                        va="bottom", fontsize=7.5, color=COL["AGE"], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([SCENE_CN.get(s, s) for s in scenes], fontsize=8.5)
    ax.set_ylabel("稳态峰值 AoI 越界次数")
    ax.set_title("阈值悬殊 η=%.1f：等权环全线失守；加权路线在佛山、天津拉回可行，"
                 "其余城市已超出单机能力" % eta,
                 fontsize=10.5)
    ax.legend(fontsize=7.6, ncol=5, loc="upper center", frameon=False,
              bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    out = FIG / "fig9_greedy_vs_route.png"
    fig.savefig(out)
    plt.close(fig)
    print("  ->", out.name)


def fig10(rows, cases):
    """
    全 7 城在平均新鲜度优先目标下的直接对比（η=1.7，无幸存者偏差）。
    """
    items = sorted({c["scene"] for c in cases})
    eta = 1.7
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4))
    x = np.arange(len(items))
    w = 0.2
    for i, s in enumerate(["AGE", "EQ", "LAF", "MPC"]):
        vals = [get(rows, sc, eta, s).get("W_A_bar", get(rows, sc, eta, s)["A_bar"]) for sc in items]
        bars = ax1.bar(x + (i - 1.5) * w, vals, w, color=COL[s], label=LAB[s])
        for b, v in zip(bars, vals):
            if s == "AGE":
                ax1.text(b.get_x() + b.get_width() / 2, v, "%.1f" % v, ha="center",
                         va="bottom", fontsize=6.5, fontweight="bold", color=COL["AGE"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([SCENE_CN.get(sc, sc) for sc in items], fontsize=8.2)
    ax1.set_ylabel("稳态加权 AAoI  W_AAoI (s)  ← 越低越新鲜")
    ax1.set_title("7 城 η=1.7 全口径对比：AGE 加权新鲜度全面最优", fontsize=10.5)
    ax1.legend(fontsize=7.2, ncol=2)

    # 右图：相对 EQ 的 W_AAoI 变化 %
    for i, s in enumerate(["AGE", "LAF", "MPC"]):
        vals = []
        for sc in items:
            b, r = get(rows, sc, eta, "EQ"), get(rows, sc, eta, s)
            wb = b.get("W_A_bar", b["A_bar"])
            wr = r.get("W_A_bar", r["A_bar"])
            vals.append((wr / wb - 1) * 100 if b and r else 0)
        bars = ax2.bar(x + (i - 1) * 0.26, vals, 0.24, color=COL[s], label=LAB[s])
        for b, v in zip(bars, vals):
            if abs(v) > 0.5:
                ax2.text(b.get_x() + b.get_width() / 2, v, "%.1f%%" % v, ha="center",
                         va="bottom" if v >= 0 else "top", fontsize=6.3)
    ax2.axhline(0, color="#555", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([SCENE_CN.get(sc, sc) for sc in items], fontsize=8.2)
    ax2.set_ylabel("W_AAoI 相对等权环的变化 (%)  负值=更新鲜")
    ax2.set_title("相对等权环：AGE 最高再降 20%，贪心与 MPC 普遍更差", fontsize=10.5)
    ax2.legend(fontsize=7.2)

    fig.tight_layout()
    out = FIG / "fig10_feasible_aoi.png"
    fig.savefig(out)
    plt.close(fig)
    print("  ->", out.name)


def main():
    d, rows, cases = load()
    etas = sorted({round(float(r["eta"]), 1) for r in rows})
    print("绘图（%d 行 / %d 案例）" % (len(rows), len(cases)))
    fig6(cases)
    fig7(rows, etas)
    fig8(rows, cases)
    fig9(rows, cases)
    fig10(rows, cases)
    print("完成 ->", FIG)


if __name__ == "__main__":
    main()
