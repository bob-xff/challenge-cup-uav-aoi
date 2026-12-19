"""
run_all.py —— 校验 + 全量实验 + 数据导出

产出:
  data/validation.json     五组校验结果
  data/metrics.csv         主实验：预设 × 策略 × 指标
  data/sensitivity.csv     阈值敏感性扫描
  data/mpc_horizon.csv     MPC 视野长度消融
  data/timeseries.json     时序（供绘图与交互演示）
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np

import aop_sim as S
import age_route as AR

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

# AGE 为唯一本方案算法；PRP / PRPo / IDX / LAF / MPC 为对比基线样例
STRATS = ["AGE", "PRP", "PRPo", "IDX", "LAF", "MPC"]
# 场景：real4 = 真实坐标（默认）；grid4 = 理想网格对照；corridor6 = 原始 6 路口
PRESETS = ["real4", "grid4", "corridor6"]


_AGE_CACHE: dict = {}


def run_age(c: dict):
    """本方案：平均新鲜度 AAoI 最低优先的 AGE 加权多访路线。"""
    weights = AR.derive_weights(c["N"], A_max=c["A_max"])
    key = (c["preset"], tuple(round(x, 3) for x in c["A_max"]), round(c["v_fixed"], 3))
    if key not in _AGE_CACHE:
        seq_age, _, _ = AR.optimize_age_route(
            c["poi"], A_max=c["A_max"], v=c["v_fixed"], T_h=c["T_hover"],
            seed=0, max_extra=4, quick=True, weights=weights,
        )
        _AGE_CACHE[key] = list(seq_age)
    seq_age = _AGE_CACHE[key]
    c2 = dict(c)
    c2["PRP_route"] = list(seq_age)
    c2["T_cycle"] = S.route_period(seq_age, c["poi"], c2)
    return S.run_simulation("PRP", c2)


def run_prpo(c: dict):
    """
    PRP + 离线最优恒速：扫描候选恒速，取"零越界前提下稳态能耗最低"者（对比基线）。
    """
    best = None
    for v in c["v_grid"]:
        c2 = dict(c)
        c2["v_fixed"] = v
        r = S.run_simulation("PRP", c2)
        if r.V_cnt == 0 and (best is None or r.E_bar < best[1].E_bar):
            best = (v, r)
    if best is None:                      # 所有恒速都越界：退回 v_max 的 PRP
        return S.run_simulation("PRP", c)
    return best[1]


def run_one(strategy: str, c: dict):
    if strategy == "AGE":
        return run_age(c)
    if strategy == "PRPo":
        return run_prpo(c)
    return S.run_simulation(strategy, c)


def _row(res):
    return dict(E_bar=res.E_bar, A_bar=res.A_bar, V=res.V_cnt, V_all=res.V_cnt_total,
                E_upd=res.E_per_update, peak=res.peak_ratio, visits=res.visits)


# ---------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------
def validate():
    out = {}

    # 校验 1：PRP 仿真 AAoI vs R2 算法1 解析值
    v1 = {}
    for p in PRESETS:
        c = S.load_config(p)
        r = run_one("PRP", c)
        ana = S.aa_oi_analytic(c["PRP_route"], c)
        v1[p] = dict(sim=r.A_bar, analytic=ana, err=abs(r.A_bar - ana), tol=0.5,
                     ok=abs(r.A_bar - ana) < 0.5,
                     T_cycle=c["T_cycle"], ref_T_half=c["T_cycle"] / 2)
    out["1_prp_vs_analytic"] = v1

    # 校验 2：2-POI 最小案例手算
    c2 = S.load_config("grid4")
    d = 100.0
    c2.update(poi=[(100.0, 0.0), (100.0, 100.0)], poi_name=["A", "B"], N=2,
              PRP_route=[0, 1], depot=(100.0, -50.0))
    c2["T_cycle"] = S.route_period([0, 1], c2["poi"], c2)
    c2["A_max"] = [200.0, 200.0]
    r2 = S.run_simulation("PRP", c2)
    th = (d / c2["v_fixed"] + c2["T_hover"])          # 单向耗时
    A_hand = th                                       # 每点 gap = 2*th，AAoI = gap/2 = th
    out["2_two_poi"] = dict(sim=r2.A_bar, hand=A_hand, err=abs(r2.A_bar - A_hand),
                            tol=1e-2, ok=abs(r2.A_bar - A_hand) < 1e-2)

    # 校验 3：MPC 视野消融（K = 3 / 4 / N）
    v3 = {}
    for p in PRESETS:
        base = S.load_config(p)
        rows = []
        for K in sorted({3, 4, base["N"]}):
            c = dict(base)
            c["mpc_K"] = K
            r = S.run_simulation("MPC", c)
            rows.append(dict(K=K, V=r.V_cnt, A_bar=r.A_bar, E_bar=r.E_bar, peak=r.peak_ratio))
        N = base["N"]
        full = [x for x in rows if x["K"] == N][0]
        short = [x for x in rows if x["K"] < N]
        min_short = min((x["V"] for x in short), default=0)
        # 判据：满视野必须零越界，且不劣于任何短视野
        ok = (full["V"] == 0) and (full["V"] <= min_short)
        v3[p] = dict(rows=rows, full_K=N, V_full=full["V"], min_V_short=min_short,
                     monotone=[short[i]["V"] <= short[i+1]["V"] for i in range(len(short)-1)],
                     ok=ok)
    out["3_mpc_horizon"] = v3

    # 校验 4：可行性必要条件  sum 1/A_max <= N/T_cycle
    v4 = {}
    for p in PRESETS:
        base = S.load_config(p)
        base_A = list(base["A_max"])
        rows = []
        for m in base["sens_mults"]:
            c = dict(base)
            c["A_max"] = [a * m for a in base_A]
            lhs, rhs = S.feasibility_margin(c)
            r = S.run_simulation("PRP", c)
            rows.append(dict(mult=m, lhs=lhs, rhs=rhs, feasible_cond=lhs <= rhs,
                             V_prp=r.V_cnt, A_bar=r.A_bar))
        # 判据：条件成立 <=> 存在可行解；用 PRP 越界为 0 作为"实际可行"的代理
        agree = sum(1 for x in rows if x["feasible_cond"] == (x["V_prp"] == 0))
        v4[p] = dict(rows=rows, agree=agree, total=len(rows))
    out["4_feasibility_lemma"] = v4

    # 校验 5：能耗指标退化性（策略间极差占均值比例）
    v5 = {}
    for p in PRESETS:
        c = S.load_config(p)
        Es = [run_one(s, c).E_bar for s in STRATS]
        v5[p] = dict(values=Es, spread_pct=(max(Es) - min(Es)) / (sum(Es) / len(Es)) * 100)
    out["5_energy_degeneracy"] = v5

    return out


# ---------------------------------------------------------------------
# 实验
# ---------------------------------------------------------------------
def main_experiment():
    rows = []
    for p in PRESETS:
        c = S.load_config(p)
        lhs, rhs = S.feasibility_margin(c)
        weights = AR.derive_weights(c["N"], A_max=c["A_max"])
        for s in STRATS:
            r = run_one(s, c)
            w_a_bar = sum(weights[i] * r.A_bar_i[i] for i in range(c["N"]))
            rows.append(dict(preset=p, strategy=s, T_cycle=c["T_cycle"],
                             route_len=c["route_len"], feas_lhs=lhs, feas_rhs=rhs,
                             W_A_bar=w_a_bar, A_bar=r.A_bar, E_bar=r.E_bar,
                             V=r.V_cnt, V_all=r.V_cnt_total,
                             E_upd=r.E_per_update, peak=r.peak_ratio,
                             visits="|".join(map(str, r.visits))))
    return rows


def sensitivity():
    rows = []
    for p in PRESETS:
        base = S.load_config(p)
        base_A = list(base["A_max"])
        for m in base["sens_mults"]:
            c = dict(base)
            c["A_max"] = [a * m for a in base_A]
            lhs, rhs = S.feasibility_margin(c)
            for s in STRATS:
                r = run_one(s, c)
                rows.append(dict(preset=p, mult=m, strategy=s, lhs=lhs, rhs=rhs,
                                 feasible_cond=int(lhs <= rhs), E_bar=r.E_bar,
                                 A_bar=r.A_bar, V=r.V_cnt, peak=r.peak_ratio))
    return rows


def timeseries():
    """导出稳态段事件序列，供绘图与交互演示。"""
    out = {}
    for p in PRESETS:
        c = S.load_config(p)
        out[p] = dict(
            label=c["label"], poi=[list(x) for x in c["poi"]], depot=list(c["depot"]),
            poi_name=c["poi_name"], A_max=c["A_max"], T_cycle=c["T_cycle"],
            route=[i + 1 for i in c["PRP_route"]], route_len=c["route_len"],
            strategies={},
        )
        for s in STRATS:
            if s == "PRPo":
                continue
            r = run_one(s, c)
            out[p]["strategies"][s] = dict(
                t=r.t_log, A=r.A_log, v=r.v_log, tgt=r.tgt_log, E_bar=r.E_bar, A_bar=r.A_bar,
                V=r.V_cnt, visits=r.visits,
            )
    return out


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def main():
    t0 = time.time()
    print("[1/4] 校验 ...")
    val = validate()
    for k, v in val.items():
        print("   ", k, "->", json.dumps(v, ensure_ascii=False)[:160])
    (DATA / "validation.json").write_text(json.dumps(val, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[2/4] 主实验 ...")
    rows = main_experiment()
    write_csv(DATA / "metrics.csv", rows)
    for r in rows:
        print("    %-9s %-4s E=%7.2f A=%7.2f V=%5d E/upd=%7.1f" %
              (r["preset"], r["strategy"], r["E_bar"], r["A_bar"], r["V"], r["E_upd"]))

    print("[3/4] 敏感性 ...")
    srows = sensitivity()
    write_csv(DATA / "sensitivity.csv", srows)

    print("[4/4] 时序导出 ...")
    ts = timeseries()
    (DATA / "timeseries.json").write_text(json.dumps(ts, ensure_ascii=False), encoding="utf-8")

    print("完成，用时 %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
