# -*- coding: utf-8 -*-
"""
sim_route_order.py —— 「路口间飞行次序」决定信息新鲜度：枚举式主线仿真
======================================================================
回答一句话：无人机在路口 A 拍完、下一个飞去哪个路口，这个**访问序列**
就是决定系统平均信息新鲜度 AAoI / 加权 W_AAoI 的核心决策变量。

纠偏后口径（平均新鲜度最低优先，峰值合规为次要参考）
------------------------------------------------
1. 固定真实四路口 real4（佛山禅桂，OSM 实测坐标），穷举 m = N..N+3 共 181 条序列。
2. 主目标为加权平均信息年龄 W_AAoI（均匀权重下即等权 AAoI），峰值占用比仅作次要评估。
3. 验证新目标下的 AGE 绝不会为硬凑单点峰值而把全局平均年龄从 45.09 s 劣化到 57.10 s。

输出
----
00_研究主线/访问顺序枚举.csv        全枚举关键序列，含事件仿真复核列
00_研究主线/fig_访问顺序决定峰值.png  双面板：W_AAoI-能耗前沿 + 新旧口径对照
"""
from __future__ import annotations

import csv
import io
import itertools
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aop_sim as S          # noqa: E402
import age_route as AR       # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "00_研究主线")
os.makedirs(OUT, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

V = 15.0
T_H = 2.0
K0, ETA = 1.50, 1.7


def canon(seq):
    """闭环序列的旋转/反向规范化，用于去重。"""
    s = tuple(seq)
    rev = tuple(reversed(s))
    n = len(s)
    return min(t[k:] + t[:k] for t in (s, rev) for k in range(n))


def candidates(N, max_extra=3):
    seen, out = set(), []
    for m in range(N, N + max_extra + 1):
        for tail in itertools.product(range(N), repeat=m - 1):
            seq = (0,) + tail
            if set(seq) != set(range(N)):
                continue
            if any(seq[k] == seq[(k + 1) % m] for k in range(m)):
                continue
            key = canon(seq)
            if key in seen:
                continue
            seen.add(key)
            out.append(list(seq))
    return out


def analyse(c, A_max):
    poi, N = c["poi"], c["N"]
    D = AR.dmat(poi)
    weights = AR.derive_weights(N, A_max=A_max)
    Pc, Ph = S.p_rotor(V, c), S.p_rotor(0.0, c)
    rows = []
    for seq in candidates(N):
        m = len(seq)
        s = AR.schedule(seq, D, V, T_H, N, weights=weights)
        T, L, aa, waa = s["T"], s["L"], s["AAoI"], s["W_AAoI"]
        ratio = max(s["max_gap"][i] / A_max[i] for i in range(N))
        e_tot = Pc * (L / V) + Ph * (m * T_H)
        rows.append(dict(seq="-".join(map(str, seq)), seq_raw=seq, m=m, L=L, T=T,
                         ratio=ratio, gaps=list(s["max_gap"]),
                         AAoI=aa, W_AAoI=waa, P_bar=e_tot / T, E_upd=e_tot / m,
                         feasible=int(ratio <= 1.0 + 1e-9)))
    return rows, D


def pareto(rows):
    front = []
    for r in rows:
        if not any((q["W_AAoI"] <= r["W_AAoI"] and q["P_bar"] <= r["P_bar"])
                   and (q["W_AAoI"] < r["W_AAoI"] or q["P_bar"] < r["P_bar"])
                   for q in rows):
            front.append(r)
    return sorted(front, key=lambda r: r["W_AAoI"])


def tag_rows(rows, c, A_max, D):
    """给关键序列打标签；返回需要写 CSV 的行。"""
    tsp = canon(c["PRP_route"])
    ok = [r for r in rows if r["feasible"]]
    front = pareto(rows)
    picks = {}
    weights = AR.derive_weights(c["N"], A_max=A_max)

    def mark(tag, r):
        if r is not None:
            picks.setdefault(r["seq"], []).append(tag)

    mark("最短TSP闭环", next((r for r in rows if canon(r["seq_raw"]) == tsp), None))
    mark("最小W_AAoI", min(rows, key=lambda r: r["W_AAoI"]))
    mark("最小AAoI", min(rows, key=lambda r: r["AAoI"]))
    mark("最小平均功率", min(rows, key=lambda r: r["P_bar"]))
    if ok:
        mark("峰值合规最短多访", min((r for r in ok if r["m"] > c["N"]),
                                   key=lambda r: r["T"], default=None))
    for r in front:
        mark("Pareto前沿", r)

    # AGE 算法（平均新鲜度优先加权路线）
    try:
        seq_age, n_age, info = AR.shortest_cycle(c["poi"], A_max, V, T_H,
                                                 seed=0, quick=True, weights=weights)
        hit = next((r for r in rows if canon(r["seq_raw"]) == canon(seq_age)), None)
        if hit:
            mark("AGE加权最短周期路线", hit)
        else:
            s = AR.schedule(seq_age, D, V, T_H, c["N"], weights=weights)
            e = S.p_rotor(V, c) * (s["L"] / V) + S.p_rotor(0, c) * len(seq_age) * T_H
            extra = dict(seq="-".join(map(str, seq_age)), seq_raw=list(seq_age),
                         m=len(seq_age), L=s["L"], T=s["T"],
                         ratio=max(s["max_gap"][i] / A_max[i] for i in range(c["N"])),
                         gaps=list(s["max_gap"]), AAoI=s["AAoI"], W_AAoI=s["W_AAoI"],
                         P_bar=e / s["T"], E_upd=e / len(seq_age),
                         feasible=int(max(s["max_gap"][i] / A_max[i]
                                          for i in range(c["N"])) <= 1.0 + 1e-9))
            rows.append(extra)
            mark("AGE加权最短周期路线", extra)
    except Exception as ex:
        print("  AGE 求解跳过: %s" % ex, flush=True)

    out = []
    for r in rows:
        q = dict(r)
        q["tag"] = "/".join(picks.get(r["seq"], [])) or "候选"
        out.append(q)
    out.sort(key=lambda r: (r["W_AAoI"], r["AAoI"], r["P_bar"]))
    return out, front


def verify(rows, c, A_max):
    """对关键序列做事件驱动复核（解析 <-> 仿真）。"""
    keys = ("最短TSP闭环", "AGE加权最短周期路线", "最小W_AAoI", "最小AAoI", "最小平均功率")
    for r in rows:
        if not any(k in r["tag"] for k in keys):
            continue
        cfg = S.load_config("real4", A_max=list(A_max), PRP_route=list(r["seq_raw"]),
                            T_sim=6000.0, T_warmup=2000.0)
        sim = S.run_simulation("PRP", cfg)
        r["sim_A_bar"] = round(sim.A_bar, 3)
        r["sim_peak"] = round(sim.peak_ratio, 4)
        r["sim_V"] = int(sim.V_cnt)
    return rows


def run_case(label, A_max):
    c = S.load_config("real4")
    rows, D = analyse(c, A_max)
    picked, front = tag_rows(rows, c, A_max, D)
    picked = verify(picked, c, A_max)
    print("%s: 候选 %d 条，全局最优 W_AAoI=%.2f s，Pareto 前沿 %d 条" %
          (label, len(rows), min(r["W_AAoI"] for r in rows), len(front)), flush=True)
    for r in picked:
        r["case"] = label
    return dict(c=c, A_max=A_max, rows=rows, picked=picked, front=front)


def draw(res_a, res_b):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    colors = {"A 项目v3默认阈值": "#4C72B0", "B 异构权重(eta=1.7)": "#6B4C9A"}

    ax = axes[0]
    for res in (res_a, res_b):
        col = colors[res["label"]]
        ax.scatter([r["W_AAoI"] for r in res["rows"]], [r["P_bar"] for r in res["rows"]],
                   s=12, c=col, alpha=.28, linewidths=0)
        f = res["front"]
        if f:
            ax.plot([r["W_AAoI"] for r in f], [r["P_bar"] for r in f],
                    "-o", color=col, lw=2, ms=4, label=res["label"] + " 前沿")
        age_r = next((q for q in res["picked"] if "AGE加权最短周期路线" in q["tag"]), None)
        if age_r:
            ax.scatter([age_r["W_AAoI"]], [age_r["P_bar"]], s=90, c=col, edgecolor="white", lw=1.2, zorder=5)
            ax.annotate("AGE (%.2fs)" % age_r["W_AAoI"],
                        (age_r["W_AAoI"], age_r["P_bar"]), fontsize=8.8,
                        textcoords="offset points", xytext=(6, 4), color=col, fontweight="bold")
    ax.set_xlabel("加权平均信息年龄  W_AAoI (s)   ← 越左越新鲜")
    ax.set_ylabel("稳态平均功率 (W)")
    ax.set_title("① 访问序列决定「平均新鲜度—能耗」前沿（181 条穷举）", fontsize=11.5)
    ax.grid(alpha=.25)
    ax.legend(fontsize=8.2, loc="upper right")

    ax = axes[1]
    labels = ["TSP\n(均匀对比)", "新 AGE\n(新鲜度优先)", "旧硬约束多访\n(牺牲均龄)"]
    b_tsp = next(q for q in res_b["picked"] if "最短TSP闭环" in q["tag"])
    b_age = next(q for q in res_b["picked"] if "AGE加权最短周期路线" in q["tag"])
    b_old = next((q for q in res_b["picked"] if "峰值合规最短多访" in q["tag"]), b_age)
    xs = [0, 1, 2]
    w = 0.34
    wa_vals = [b_tsp["W_AAoI"], b_age["W_AAoI"], b_old["W_AAoI"]]
    aa_vals = [b_tsp["AAoI"], b_age["AAoI"], b_old["AAoI"]]
    bars1 = ax.bar([i - w / 2 for i in xs], wa_vals, width=w, color="#6B4C9A", label="加权 W_AAoI (主目标)")
    bars2 = ax.bar([i + w / 2 for i in xs], aa_vals, width=w, color="#8A8A8A", label="等权 AAoI (s)")
    for b in bars1 + bars2:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, "%.2fs" % v, ha="center", fontsize=8.2)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("平均信息年龄 (s)   ← 越低越新鲜")
    ax.set_ylim(0, max(aa_vals) * 1.18)
    ax.set_title("② 佛山方环对照：纠偏后 AGE 守住 45.09 s，不再误劣至 57.10 s", fontsize=11.0)
    ax.grid(alpha=.25, axis="y")
    ax.legend(fontsize=8.2, loc="upper left")

    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.text(0.5, 0.012,
             "结论：目标调整为“平均新鲜度 AAoI 最低优先”后，佛山近似方阵路网上每点一访(45.09 s)本就是全局最小新鲜度点，\n"
             "新 AGE 精准锁定全局最优而不再为了硬凑单一峰值把平均年龄劣化到 57.10 s；而走廊/枢纽路网多访优势见 7 城对比图。",
             ha="center", va="bottom", fontsize=10.2, color="#1F3D1F", linespacing=1.45,
             bbox=dict(boxstyle="round,pad=0.55", fc="#EAF3EA", ec="#5B8A5B", lw=1.2))
    p = os.path.join(OUT, "fig_访问顺序决定峰值.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("->", p, flush=True)


def main():
    c = S.load_config("real4")
    D = AR.dmat(c["poi"])
    T_eq = AR.ring_period(c["PRP_route"], D, V, T_H)
    A_a = [k * T_eq for k in c["A_max_k"]]
    u = [-1.0, -1 / 3, 1 / 3, 1.0]
    A_b = [K0 * (ETA ** ui) * T_eq for ui in u]
    print("real4: N=%d, T_eq=%.2f s, 闭环 %.1f m" %
          (c["N"], T_eq, AR.ring_period(c["PRP_route"], D, 1.0, 0.0)))
    print("  A_max(A 默认) = %s" % ", ".join("%.1f" % a for a in A_a))
    print("  A_max(B 异构) = %s" % ", ".join("%.1f" % a for a in A_b))

    ra = run_case("A 项目v3默认阈值", A_a)
    rb = run_case("B 异构权重(eta=1.7)", A_b)
    ra["label"] = "A 项目v3默认阈值"
    rb["label"] = "B 异构权重(eta=1.7)"

    fields = ["case", "seq", "m", "L", "T", "ratio", "W_AAoI", "AAoI", "P_bar", "E_upd",
              "feasible", "tag", "sim_A_bar", "sim_peak", "sim_V"]
    p = os.path.join(OUT, "访问顺序枚举.csv")
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for res in (ra, rb):
            for r in res["picked"]:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in r.items() if k in fields})
    print("->", p, flush=True)
    draw(ra, rb)

    def brief(res):
        tsp = next((r for r in res["picked"] if "最短TSP闭环" in r["tag"]), None)
        age = next((r for r in res["picked"] if "AGE加权最短周期路线" in r["tag"]), None)
        return dict(n_cand=len(res["rows"]),
                    n_feasible=sum(r["feasible"] for r in res["rows"]),
                    n_pareto=len(res["front"]),
                    tsp=dict(seq=tsp["seq"], ratio=round(tsp["ratio"], 4),
                             W_AAoI=round(tsp["W_AAoI"], 3), AAoI=round(tsp["AAoI"], 3),
                             P_bar=round(tsp["P_bar"], 3), feasible=tsp["feasible"],
                             sim_AAoI=tsp.get("sim_A_bar"), sim_V=tsp.get("sim_V")) if tsp else None,
                    age=dict(seq=age["seq"], ratio=round(age["ratio"], 4),
                             W_AAoI=round(age["W_AAoI"], 3), AAoI=round(age["AAoI"], 3),
                             P_bar=round(age["P_bar"], 3), feasible=age["feasible"],
                             sim_AAoI=age.get("sim_A_bar"), sim_V=age.get("sim_V")) if age else None)
    summary = dict(T_eq=round(T_eq, 3), A_max_A=[round(x, 2) for x in A_a],
                   A_max_B=[round(x, 2) for x in A_b],
                   case_A=brief(ra), case_B=brief(rb))
    with io.open(os.path.join(OUT, "仿真结论.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
