# -*- coding: utf-8 -*-
"""
compare_cross_sim.py —— 两套点位口径下的多路口对比仿真对照
============================================================
基线  : data/multi_scene.json        （scenes_osm.json，OSM 信号灯簇，不等距真实路网）
新口径: data/multi_scene_cross.json  （scenes_cross.json，航拍复核的标准十字路口）

输出 figures/multi_cross/ 下的对照图与数据表，回答一个问题：
把场景换成「规整标准十字」之后，最短周期路线 / 贪心 / MPC 的结论还成立吗？
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "figures" / "multi_cross"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "savefig.dpi": 170,
    "savefig.bbox": "tight", "axes.grid": True,
    "grid.color": "#EDEBE4", "grid.linewidth": 0.7,
})

ORDER = ["AGE", "EQ", "LAF", "IDX", "MPC"]
COL = {"AGE": "#6B4C9A", "EQ": "#8A8A8A", "LAF": "#993C1D",
       "IDX": "#BA7517", "MPC": "#185FA5"}
SCENE_CN = {"foshan4": "佛山禅城", "shenzhen4": "深圳福田4", "shenzhen6": "深圳福田6",
            "hangzhou4": "杭州西湖", "beijing6": "北京朝阳", "nanjing5": "南京鼓楼",
            "tianjin4": "天津和平"}
ETAS = [1.0, 1.2, 1.4, 1.7, 2.0]
KEYS = list(SCENE_CN)


def load(stem):
    d = json.loads((DATA / (stem + ".json")).read_text(encoding="utf-8"))
    rows = d["rows"]
    for r in rows:
        for k in ("E_bar", "A_bar", "W_A_bar", "T_cycle", "T_ref", "peak", "eta"):
            if k in r:
                r[k] = float(r[k])
        for k in ("V", "V_all", "N", "feasible", "feasible_route"):
            r[k] = int(r[k])
    return rows, d["cases"]


def get(rows, scene, eta, strat):
    return next((r for r in rows if r["scene"] == scene and
                 abs(r["eta"] - eta) < 1e-9 and r["strategy"] == strat), None)


def t_eq_of(cases, key):
    return next(c["T_eq"] for c in cases if c["scene"] == key and
                abs(c["eta"] - 1.0) < 1e-9)


def gap_ratio(scenes, key):
    g = [x for x in scenes[key]["ring_gaps_m"] if x > 0]
    return max(g) / min(g) if g else float("nan")


def main():
    old_rows, old_cases = load("multi_scene")
    new_rows, new_cases = load("multi_scene_cross")
    old_sc = json.loads((DATA / "scenes_osm.json").read_text(encoding="utf-8"))
    new_sc = json.loads((DATA / "scenes_cross.json").read_text(encoding="utf-8"))

    # ---------- 逐行对照表 ----------
    out = []
    for key in KEYS:
        for eta in ETAS:
            for s in ORDER:
                a, b = get(old_rows, key, eta, s), get(new_rows, key, eta, s)
                out.append(dict(场景=key, eta=eta, 策略=s,
                                旧_周期=round(a["T_cycle"], 2), 新_周期=round(b["T_cycle"], 2),
                                旧_AAoI=round(a["A_bar"], 3), 新_AAoI=round(b["A_bar"], 3),
                                旧_越界=a["V"], 新_越界=b["V"],
                                旧_可行=a["feasible"], 新_可行=b["feasible"],
                                旧_功率=round(a["E_bar"], 2), 新_功率=round(b["E_bar"], 2)))
    with io.open(FIG / "两套口径逐组对照.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    # ---------- 关键统计 ----------
    st = {}
    for tag, rows, cases in (("旧", old_rows, old_cases), ("新", new_rows, new_cases)):
        trig = [c for c in cases if max(c["n_age"]) > 1]
        feas = {s: sum(1 for r in rows if r["strategy"] == s and r["feasible"] == 1)
                for s in ORDER}
        v17 = {s: sum(int(r["V"]) for r in rows if r["strategy"] == s and
                      abs(r["eta"] - 1.7) < 1e-9) for s in ORDER}
        diffs = []
        for key in KEYS:
            for eta in ETAS:
                a, b = get(rows, key, eta, "AGE"), get(rows, key, eta, "EQ")
                if a and b:
                    wa = a.get("W_A_bar", a["A_bar"])
                    wb = b.get("W_A_bar", b["A_bar"])
                    diffs.append((wa - wb) / wb * 100)
        st[tag] = dict(trig=trig, feas=feas, v17=v17,
                       diff=np.array(diffs),
                       teq=[t_eq_of(cases, k) for k in KEYS],
                       gapr=[gap_ratio(old_sc if tag == "旧" else new_sc, k) for k in KEYS])
        print("[%s] 加权触发 %d/35 组；可行案例 %s；η=1.7 越界 %s" %
              (tag, len(trig), feas, v17))
        print("     AGE-EQ AAoI 差：均值 %+.2f%%，不劣于 EQ 的组 %d/%d" %
              (st[tag]["diff"].mean(), int((st[tag]["diff"] <= 1e-6).sum()),
               len(st[tag]["diff"])))

    # ---------- 图 11：四联对照 ----------
    fig, ax = plt.subplots(2, 2, figsize=(13.2, 8.2))
    x = np.arange(len(KEYS))
    w = 0.38
    ax[0, 0].bar(x - w / 2, st["旧"]["teq"], w, label="信号灯簇（原）", color="#8A8A8A")
    ax[0, 0].bar(x + w / 2, st["新"]["teq"], w, label="标准十字（新）", color="#6B4C9A")
    ax[0, 0].set_xticks(x, [SCENE_CN[k] for k in KEYS], rotation=30, ha="right", fontsize=8)
    ax[0, 0].set_ylabel("等权闭环周期 T_eq (s)")
    ax[0, 0].set_title("(a) 场景尺度：换成标准十字后周期整体变长", fontsize=10)
    ax[0, 0].legend(fontsize=8)

    ax[0, 1].bar(x - w / 2, st["旧"]["gapr"], w, label="信号灯簇（原）", color="#8A8A8A")
    ax[0, 1].bar(x + w / 2, st["新"]["gapr"], w, label="标准十字（新）", color="#6B4C9A")
    ax[0, 1].axhline(1.5, ls="--", lw=1, color="#B0453A")
    ax[0, 1].set_xticks(x, [SCENE_CN[k] for k in KEYS], rotation=30, ha="right", fontsize=8)
    ax[0, 1].set_ylabel("环间距 max/min")
    ax[0, 1].set_title("(b) 路网不等距程度（越接近 1 越规整）", fontsize=10)
    ax[0, 1].legend(fontsize=8)

    xs = np.arange(len(ORDER))
    ax[1, 0].bar(xs - w / 2, [st["旧"]["feas"][s] for s in ORDER], w,
                 label="信号灯簇（原）", color="#8A8A8A")
    ax[1, 0].bar(xs + w / 2, [st["新"]["feas"][s] for s in ORDER], w,
                 label="标准十字（新）", color="#6B4C9A")
    ax[1, 0].set_xticks(xs, ORDER)
    ax[1, 0].set_ylim(0, 35)
    ax[1, 0].set_ylabel("可行案例数 / 35")
    ax[1, 0].set_title("(c) 五策略守住峰值 AoI 的案例数", fontsize=10)
    ax[1, 0].legend(fontsize=8)

    ax[1, 1].bar(xs - w / 2, [st["旧"]["v17"][s] for s in ORDER], w,
                 label="信号灯簇（原）", color="#8A8A8A")
    ax[1, 1].bar(xs + w / 2, [st["新"]["v17"][s] for s in ORDER], w,
                 label="标准十字（新）", color="#6B4C9A")
    ax[1, 1].set_xticks(xs, ORDER)
    ax[1, 1].set_ylabel("η=1.7 时 7 场景越界总次数")
    ax[1, 1].set_title("(d) 阈值悬殊时的越界次数", fontsize=10)
    ax[1, 1].legend(fontsize=8)

    fig.suptitle("标准十字路口实景包 × 多路口对比仿真：两套点位口径并列对照",
                 fontsize=12.5, y=1.01)
    fig.tight_layout()
    p11 = FIG / "fig11_新旧口径四联对照.png"
    fig.savefig(p11)
    plt.close(fig)

    # ---------- 图 12：AGE 相对 EQ 的增益按 η 展开 ----------
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for tag, rows, ls, mk in (("旧", old_rows, "-", "o"), ("新", new_rows, "--", "s")):
        ys = []
        for eta in ETAS:
            ds = []
            for key in KEYS:
                a, b = get(rows, key, eta, "AGE"), get(rows, key, eta, "EQ")
                wa = a.get("W_A_bar", a["A_bar"])
                wb = b.get("W_A_bar", b["A_bar"])
                ds.append((wa - wb) / wb * 100)
            ys.append(np.mean(ds))
        ax.plot(ETAS, ys, ls=ls, marker=mk, color=COL["AGE"] if tag == "新" else "#B0453A",
                label="%s口径：AGE 相对 EQ 的 AAoI 变化" % tag, lw=1.8, ms=5)
    ax.axhline(0, color="#555", lw=1)
    ax.set_xlabel("阈值悬殊度 η")
    ax.set_ylabel("平均 W_AAoI 变化 (%)  负值=更优")
    ax.set_title("AGE 加权多访路线随 η 的新鲜度增益（负值越低越新鲜）", fontsize=10.5)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    p12 = FIG / "fig12_加权路线增益随eta.png"
    fig.savefig(p12)
    plt.close(fig)

    # ---------- 结论数值落盘 ----------
    summary = dict(
        note="旧=scenes_osm.json 信号灯簇；新=scenes_cross.json 标准十字路口",
        weighted_trigger={t: len(st[t]["trig"]) for t in st},
        feasible={t: st[t]["feas"] for t in st},
        violations_eta17={t: st[t]["v17"] for t in st},
        age_vs_eq_aaoi_mean_pct={t: round(float(st[t]["diff"].mean()), 3) for t in st},
        age_not_worse_than_eq={t: int((st[t]["diff"] <= 1e-6).sum()) for t in st},
        total_cases=35,
        T_eq={t: {k: round(v, 1) for k, v in zip(KEYS, st[t]["teq"])} for t in st},
        gap_ratio={t: {k: round(v, 2) for k, v in zip(KEYS, st[t]["gapr"])} for t in st},
    )
    (FIG / "对比结论数据.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", p11.name, p12.name, "两套口径逐组对照.csv", "对比结论数据.json")


if __name__ == "__main__":
    main()
