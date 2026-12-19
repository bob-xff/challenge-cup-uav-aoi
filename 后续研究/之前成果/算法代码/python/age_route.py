"""
age_route.py —— 以平均信息新鲜度 AAoI 最低为核心目标的 AGE 加权多访路线算法
========================================================================

核心问题
--------
给定巡查点集合、各路口重要度/紧迫度权重（或参考阈值 A_max_i）、悬停时长 T_h、航速 v，
**怎样排一条闭合路线（含关键路口一圈多访策略），使系统加权平均信息年龄 W_AAoI / 等权 AAoI 最低？**

纠偏说明（平均新鲜度优先，合规降为次要约束）
--------------------------------------------
旧版仅优化 `1e4 * max(0, ratio - 1) + T`，把“平均新鲜度 AAoI”彻底丢弃，且一满足单圈峰值即提前
终止，导致大量场景退化成普通 TSP（EQ），甚至为了硬保单一峰值而把全局 AAoI 显著拉高。
新版严格遵循“**平均信息年龄 AAoI 最低是第一核心目标，峰值合不合规是次要参考**”：
1. 若无显式权重，按 `w_i ∝ 1 / A_max_i`（归一化）定义路口新鲜度权重；当阈值均匀时自动退化为
   等权系统平均年龄 AAoI = (1/N) · ∑ AAoI_i。
2. 代价函数直接最小化 `W_AAoI(π) + w_viol · max(0, ratio - 1)`，其中次要软惩罚 `w_viol` 极小
   （默认 0.05），绝不以拉高平均信息年龄为代价去硬凑峰值阈值。
3. 求解器采用“波束多访扩展 + 全位点插入 + relocate 精确下降 + 多起点模拟退火”搜寻顺路中继与
   高权重路口多访路线，并保证所得路线在主目标 W_AAoI 上严格不劣于等权 TSP 基线。
"""

from __future__ import annotations

import itertools
import math
import random
from typing import Sequence

# =====================================================================
# 0. 基础
# =====================================================================
def dmat(poi: Sequence[Sequence[float]]) -> list[list[float]]:
    n = len(poi)
    return [[math.dist(poi[i], poi[j]) for j in range(n)] for i in range(n)]


def derive_weights(N: int, A_max=None, weights=None) -> list[float]:
    """生成归一化路口新鲜度权重：若未显式给定权重，按 1/A_max 导出（均匀阈值退化为 1/N）。"""
    if weights is not None:
        raw = [max(float(w), 1e-9) for w in weights]
    elif A_max is not None and all(math.isfinite(float(a)) and float(a) > 0 for a in A_max):
        raw = [1.0 / float(a) for a in A_max]
    else:
        raw = [1.0] * N
    tot = sum(raw)
    return [x / tot for x in raw]


def schedule(seq: Sequence[int], D, v: float, T_h: float, N: int, weights=None):
    """
    给定闭环访问序列，返回每点重访间隔与新鲜度指标。

    T       周期 (s)
    L       环长 (m)
    gaps[i] 点 i 的相邻重访间隔列表 (s)
    AAoI_i  各点稳态平均 AoI (s)
    AAoI    系统等权平均 AoI (s)
    W_AAoI  系统加权平均 AoI (s)
    """
    m = len(seq)
    times, acc = [], 0.0
    for k in range(1, m + 1):
        acc += D[seq[k - 1]][seq[k % m]] / v + T_h
        times.append(acc)
    T = times[-1]
    L = sum(D[seq[k]][seq[(k + 1) % m]] for k in range(m))

    gaps: list[list[float]] = [[] for _ in range(N)]
    gaps[seq[0]].append(0.0)
    for k in range(1, m):
        gaps[seq[k]].append(times[k - 1])

    out_g, max_gap = [], []
    for i in range(N):
        tv = sorted(gaps[i])
        if not tv:
            out_g.append([])
            max_gap.append(float("inf"))
            continue
        g = [tv[k + 1] - tv[k] for k in range(len(tv) - 1)]
        g.append(tv[0] + T - tv[-1])
        out_g.append(g)
        max_gap.append(max(g))

    aa_i, ok = [], True
    for i in range(N):
        if not out_g[i]:
            ok = False
            aa_i.append(float("inf"))
        else:
            aa_i.append(sum(g * g / 2.0 for g in out_g[i]) / T)
    w_norm = derive_weights(N, weights=weights)
    aaoi = (sum(aa_i) / N) if ok else float("inf")
    w_aaoi = sum(w_norm[i] * aa_i[i] for i in range(N)) if ok else float("inf")
    return dict(T=T, L=L, gaps=out_g, max_gap=max_gap,
                AAoI_i=aa_i, AAoI=aaoi, W_AAoI=w_aaoi, weights=w_norm)


def ring_period(seq, D, v, T_h):
    m = len(seq)
    return sum(D[seq[k]][seq[(k + 1) % m]] for k in range(m)) / v + m * T_h


# =====================================================================
# 1. 路线评价（主目标 = 加权/平均 AAoI 最低，次要 = 软峰值参考）
# =====================================================================
def evaluate(seq, D, A_max, v, T_h):
    """返回 (ratio, T, AAoI)；ratio = max_i g_i/A_max_i，>1 即违约。"""
    N = len(A_max)
    s = schedule(seq, D, v, T_h, N)
    ratio = max(s["max_gap"][i] / A_max[i] for i in range(N))
    return ratio, s["T"], s["AAoI"]


def evaluate_freshness(seq, D, A_max, v, T_h, weights=None):
    """返回 (W_AAoI, AAoI, ratio, T)。"""
    N = len(A_max)
    w_norm = derive_weights(N, A_max=A_max, weights=weights)
    s = schedule(seq, D, v, T_h, N, weights=w_norm)
    ratio = max(s["max_gap"][i] / A_max[i] for i in range(N))
    return s["W_AAoI"], s["AAoI"], ratio, s["T"]


def make_cost(D, A_max, v, T_h, weights=None, w_viol=0.05):
    """主目标为 W_AAoI（均匀权重下即系统 AAoI），次要项为轻量峰值越界软惩罚。"""
    N = len(A_max)
    w_norm = derive_weights(N, A_max=A_max, weights=weights)

    def cost(seq):
        w_aa, _, r, _ = evaluate_freshness(seq, D, A_max, v, T_h, weights=w_norm)
        return w_aa + w_viol * max(0.0, r - 1.0) + 1e-4 * r

    return cost


# =====================================================================
# 2. 初始构造
# =====================================================================
def _init_angle(poi, n):
    """按极角把各点的多次访问均匀铺开（对凸/近凸点集效果好）。"""
    N = len(poi)
    cx = sum(p[0] for p in poi) / N
    cy = sum(p[1] for p in poi) / N
    slots = []
    m = sum(n)
    for i in range(N):
        base = math.atan2(poi[i][1] - cy, poi[i][0] - cx)
        for k in range(n[i]):
            ang = base + 2 * math.pi * k / n[i]
            slots.append((ang % (2 * math.pi), i))
    slots.sort()
    return [i for _, i in slots]


def _init_nn(poi, n, D):
    left = list(n)
    seq, cur = [0], 0
    left[0] -= 1
    while sum(left) > 0:
        cand = [i for i in range(len(poi)) if left[i] > 0]
        nxt = min(cand, key=lambda i: D[cur][i])
        seq.append(nxt)
        left[nxt] -= 1
        cur = nxt
    return seq


def _init_star(poi, n, D):
    """按"最紧阈值先插队"的顺序：阈值严的点分散到等分位置。"""
    N = len(poi)
    m = sum(n)
    seq = [None] * m
    # 阈值严的点先占位（等间隔），宽松的后填
    order = sorted(range(N), key=lambda i: -n[i])
    pos = list(range(m))
    # 每个点取 n_i 个尽量等距的位置
    taken = []
    for i in order:
        want = []
        step = m / n[i]
        for k in range(n[i]):
            want.append((k * step) % m)
        for w in want:
            # 找最近的空闲位置
            for off in range(m):
                cand = (int(round(w)) + off) % m
                if cand not in taken:
                    taken.append(cand)
                    seq[cand] = i
                    break
    return [x if x is not None else 0 for x in seq]


def _init_insert(poi, n, D, v, T_h, A_max):
    """
    构造式初值：先取等权最短环，再把"超额访问"逐次切入该点最长的弧。

    为什么必须专门构造：纯随机/交换邻域几乎走不到"重复访问均匀铺开"的结构，
    退火会把同一点的两次访问停在首尾相邻（间隔仅一个悬停），看似省长度、
    实际峰值间隔没降。这里每插入一次就把最长弧一分为二，天然做均匀化。
    """
    N = len(poi)
    seq = list(_init_nn(poi, [1] * N, D))
    left = [max(0, n[i] - 1) for i in range(N)]
    while sum(left) > 0:
        sch = schedule(seq, D, v, T_h, N)
        cand = [i for i in range(N) if left[i] > 0]
        j = max(cand, key=lambda i: sch["max_gap"][i] / A_max[i])
        m = len(seq)
        positions = [k for k in range(m) if seq[k] == j]
        # 找一个"最长的、两端都是 j 的弧"
        best_gap, best_a, best_b = -1.0, positions[0], positions[0]
        for t in range(len(positions)):
            a = positions[t]
            b = positions[(t + 1) % len(positions)]
            d, k, steps = 0.0, a, 0
            while k != b and steps <= m:
                d += D[seq[k]][seq[(k + 1) % m]]
                k = (k + 1) % m
                steps += 1
            if d > best_gap:
                best_gap, best_a, best_b = d, a, b

        # 在该弧的"一半距离"处插入，把弧一分为二——这才是均匀化。
        # （旧实现直接 insert(best_a+1)，等于把 j 插到自己后面，间隔只剩一个悬停，
        #   导致搜索长期停在这个退化解上，访问次数被迫一路加严。）
        segs, k = [], best_a
        while True:
            k2 = (k + 1) % m
            segs.append((k, k2, D[seq[k]][seq[k2]]))
            if k2 == best_b:
                break
            k = k2
        total = sum(s[2] for s in segs)
        target, acc, ins = total / 2.0, 0.0, m
        for (_, q, dd) in segs:
            if acc + dd >= target:
                ins = q if q != 0 else m
                break
            acc += dd
        seq.insert(ins, j)
        left[j] -= 1
    return seq


def _refine(seq, cost, max_pass=40):
    """
    精确 relocate 下降：把每个站取出、尝试插到每个位置，取最优，直到无法改进。

    这一步是必需的。随机 swap 的概率性太强，而"把某点的重复访问从相邻位置
    挪到均匀位置"恰恰是若干步单向改进的组合，随机邻域容易被局部最优卡住
    （实测：阈值 20 s/400 s 的方形案例，纯退火把 gap 卡在 32.3 s 不动，
      加 relocate 后正确收敛到 17.3 s）。
    """
    seq = list(seq)
    cur = cost(seq)
    m = len(seq)
    for _ in range(max_pass):
        best_c, best_seq = cur, None
        for a in range(m):
            for b in range(m):
                if a == b:
                    continue
                cand = seq[:a] + seq[a + 1:]
                cand.insert(b, seq[a])
                c = cost(cand)
                if c < best_c - 1e-9:
                    best_c, best_seq = c, cand
        if best_seq is None:
            break
        seq, cur = best_seq, best_c
    return seq, cur


# =====================================================================
# 3. 局部搜索
# =====================================================================
def _anneal(seq, cost, restarts=24, iters=1500, seed=0, T0=20.0, Tend=0.05):
    """多起点 + 模拟退火（swap / relocate 两种邻域）。"""
    rng = random.Random(seed)
    m = len(seq)
    best_seq, best_c = list(seq), cost(seq)
    for r in range(restarts):
        if r == 0:
            cur = list(seq)
        elif r == 1:
            cur = list(seq)
            rng.shuffle(cur)
        else:
            cur = list(seq)
            for _ in range(rng.randint(1, max(2, m // 2))):
                a, b = rng.sample(range(m), 2)
                cur[a], cur[b] = cur[b], cur[a]
        cur_c = cost(cur)
        T = T0
        cool = (Tend / T0) ** (1.0 / max(1, iters))
        for _ in range(iters):
            cand = list(cur)
            if rng.random() < 0.5 and m >= 2:
                a, b = rng.sample(range(m), 2)
                cand[a], cand[b] = cand[b], cand[a]
            else:
                a = rng.randrange(m)
                b = rng.randrange(m)
                x = cand.pop(a)
                cand.insert(b, x)
            cc = cost(cand)
            if cc <= cur_c or rng.random() < math.exp((cur_c - cc) / max(T, 1e-9)):
                cur, cur_c = cand, cc
                if cc < best_c - 1e-12:
                    best_seq, best_c = list(cand), cc
            T *= cool
    return best_seq, best_c


def route_search(poi, n, A_max, v, T_h, seed=0, quick=False, weights=None, w_viol=0.05):
    """给定每点访问次数 n，求加权/平均 AAoI 最低的闭环访问顺序。"""
    D = dmat(poi)
    cost = make_cost(D, A_max, v, T_h, weights=weights, w_viol=w_viol)

    cands = []
    for init in (_init_angle(poi, n), _init_nn(poi, n, D), _init_star(poi, n, D),
                 _init_insert(poi, n, D, v, T_h, A_max)):
        cands.append(list(init))
    uniq, seen = [], set()
    for s in cands:
        key = tuple(s)
        if key not in seen:
            seen.add(key)
            uniq.append(s)

    best_seq, best_c = None, float("inf")
    for idx, s in enumerate(uniq):
        s2, c2 = _refine(s, cost)
        if c2 < cost(s):
            s = s2
        seq, c = _anneal(s, cost, restarts=(5 if quick else 8), iters=(400 if quick else 900),
                         seed=seed + idx)
        seq, c = _refine(seq, cost, max_pass=15)
        if c < best_c:
            best_seq, best_c = seq, c
    return best_seq, best_c, D


# =====================================================================
# 4. 平均新鲜度优先的 AGE 多访路线完整求解
# =====================================================================
def optimize_age_route(poi, A_max=None, v=15.0, T_h=2.0, seed=0,
                       max_extra=4, beam_width=4, quick=False,
                       verbose=False, weights=None, w_viol=0.05):
    """
    从等权 TSP（每点 1 访）出发，以加权平均新鲜度 W_AAoI 最低为核心目标，
    采用波束扩展搜寻“顺路枢纽重访 / 高权重路口多访”闭环序列。

    硬保证：仅当多访方案在 W_AAoI 上不劣于等权 TSP 时才采纳，绝不负优化平均新鲜度。
    返回 (seq, n, info)
    """
    N = len(poi)
    if A_max is None:
        A_max = [1e9] * N
    D = dmat(poi)
    w_norm = derive_weights(N, A_max=A_max, weights=weights)
    cost = make_cost(D, A_max, v, T_h, weights=w_norm, w_viol=w_viol)

    # 基准：等权单访环（n = [1]*N 时 W_AAoI = AAoI = T/2，与最短 TSP 完全一致）
    seq_eq, _, _ = route_search(poi, [1] * N, [1e9] * N, v, T_h, seed=seed, quick=True)
    w_eq, aa_eq, r_eq, T_eq = evaluate_freshness(seq_eq, D, A_max, v, T_h, weights=w_norm)
    best_c = cost(seq_eq)
    best_seq, best_n, best_w = list(seq_eq), [1] * N, w_eq

    s0 = schedule(seq_eq, D, v, T_h, N, weights=w_norm)
    hist = [dict(round=0, n=list(best_n), m=N, T=T_eq, L=s0["L"],
                 ratio=r_eq, AAoI=aa_eq, W_AAoI=w_eq)]
    if verbose:
        print("      round 0 (EQ) W_AAoI=%.2f AAoI=%.2f T=%.1f ratio=%.3f" %
              (w_eq, aa_eq, T_eq, r_eq))

    frontier = [([1] * N, list(seq_eq), best_c)]
    seen_n = {tuple([1] * N)}
    for step in range(1, max_extra + 1):
        cands = []
        for n_cur, s_cur, _ in frontier:
            for add_node in range(N):
                nn = list(n_cur)
                nn[add_node] += 1
                key = tuple(nn)
                if key in seen_n:
                    continue
                seen_n.add(key)

                m_cur = len(s_cur)
                inits = [s_cur[:idx] + [add_node] + s_cur[idx:] for idx in range(m_cur + 1)]
                inits.append(_init_insert(poi, nn, D, v, T_h, A_max))
                best_ic, best_init = float("inf"), None
                for init in inits:
                    ic = cost(init)
                    if ic < best_ic:
                        best_ic, best_init = ic, init

                sr, cr = _refine(best_init, cost, max_pass=(16 if quick else 25))
                sa, _ = _anneal(sr, cost, restarts=(4 if quick else 6),
                                iters=(300 if quick else 600),
                                seed=seed + add_node + step * 17)
                sr2, cr2 = _refine(sa, cost, max_pass=15)
                loc_s, loc_c = (sr2, cr2) if cr2 < cr else (sr, cr)
                loc_w, loc_aa, loc_r, loc_T = evaluate_freshness(
                    loc_s, D, A_max, v, T_h, weights=w_norm
                )
                cands.append((nn, loc_s, loc_c, loc_w, loc_aa, loc_r, loc_T))
                if loc_c < best_c - 1e-6 and loc_w <= w_eq + 1e-9:
                    best_c, best_seq, best_n, best_w = loc_c, loc_s, nn, loc_w
        if not cands:
            break
        cands.sort(key=lambda x: x[2])
        top = cands[0]
        hist.append(dict(round=step, n=list(top[0]), m=sum(top[0]), T=top[6],
                         ratio=top[5], AAoI=top[4], W_AAoI=top[3]))
        if verbose:
            print("      round %d best n=%s W_AAoI=%.2f AAoI=%.2f ratio=%.3f" %
                  (step, top[0], top[3], top[4], top[5]))
        frontier = [(c[0], c[1], c[2]) for c in cands[:beam_width]]

    s_fin = schedule(best_seq, D, v, T_h, N, weights=w_norm)
    ratio_fin = max(s_fin["max_gap"][i] / A_max[i] for i in range(N))
    return best_seq, best_n, dict(
        T=s_fin["T"], L=s_fin["L"],
        AAoI=s_fin["AAoI"], AAoI_i=s_fin["AAoI_i"],
        W_AAoI=s_fin["W_AAoI"], weights=w_norm,
        max_gap=s_fin["max_gap"],
        feasible=(ratio_fin <= 1.0 + 1e-9),
        rounds=len(hist), hist=hist, ratio=ratio_fin,
    )


def shortest_cycle(poi, A_max, v, T_h, seed=0, max_rounds=4, quick=False,
                   verbose=False, weights=None, w_viol=0.05):
    """主入口别名：调用平均新鲜度优先的 AGE 多访路线优化器。"""
    return optimize_age_route(
        poi, A_max=A_max, v=v, T_h=T_h, seed=seed,
        max_extra=max_rounds, beam_width=4, quick=quick,
        verbose=verbose, weights=weights, w_viol=w_viol,
    )


def eq_route(poi, A_max, v, T_h, seed=0, quick=False):
    """等权 TSP 式基线：强制每点恰好访问一次（n_i ≡ 1）。"""
    N = len(poi)
    return route_search(poi, [1] * N, A_max, v, T_h, seed=seed, quick=quick)


# =====================================================================
# 5. 速度维：周期—能耗权衡
# =====================================================================
def speed_sweep(seq, poi, T_h, v_grid, p_rotor_fn, A_max=None):
    """
    固定路线扫航速。平均功率 = [P(v)·(L/v) + P(0)·T_h·m] / T。

    注意悬停功耗 P(0)≈168 W 高于巡航 P(15)≈123 W，飞得慢会让悬停占比下降，
    平均功率未必上升（P(v) 在 ~12.5 m/s 处取最小）——所以"最短周期"与"最省电"并不同向。
    """
    N = len(poi)
    D = dmat(poi)
    m = len(seq)
    L = sum(D[seq[k]][seq[(k + 1) % m]] for k in range(m))
    rows = []
    for v in v_grid:
        T = L / v + T_h * m
        energy = p_rotor_fn(v) * (L / v) + p_rotor_fn(0.0) * T_h * m
        s = schedule(seq, D, v, T_h, N)
        ratio = (max(s["max_gap"][i] / A_max[i] for i in range(N)) if A_max else float("nan"))
        rows.append(dict(v=float(v), T=T, P=energy / T, AAoI=s["AAoI"],
                         L=L, ratio=ratio, feasible=(ratio <= 1.0 if A_max else None)))
    return rows


# =====================================================================
# 6. 穷举校验（小规模，验证局部搜索是否拿到最优）
# =====================================================================
def brute_force(poi, n, A_max, v, T_h):
    """枚举全部多重集排列（m ≤ 9 时可用），返回最优 (cost, seq)。"""
    N = len(poi)
    multiset = []
    for i in range(N):
        multiset += [i] * n[i]
    m = len(multiset)
    assert m <= 9, "穷举规模过大"
    D = dmat(poi)
    cost = make_cost(D, A_max, v, T_h)
    seen, best = set(), (float("inf"), None)
    for perm in set(itertools.permutations(multiset)):
        # 消除旋转等价
        rots = tuple(min(perm[k:] + perm[:k] for k in range(m)))
        if rots in seen:
            continue
        seen.add(rots)
        c = cost(list(perm))
        if c < best[0]:
            best = (c, list(perm))
    return best


def _selftest():
    """验证新鲜度优先 AGE 求解器在对称与走廊/异构权重下严格优效且无负优化。"""
    poi = [(0, 0), (100, 0), (100, 100), (0, 100)]
    D = dmat(poi)
    seq = [0, 1, 2, 3]
    s = schedule(seq, D, 10.0, 2.0, 4)
    assert abs(s["T"] - 48) < 1e-9, s["T"]
    assert abs(s["AAoI"] - 24) < 1e-9, s["AAoI"]

    # 1. 均匀方阵且等权：单访 TSP 已经最紧凑，AGE 不得做拉高 AAoI 的负优化
    A_eq = [100.0] * 4
    seq2, n2, info2 = shortest_cycle(poi, A_eq, 10.0, 2.0, quick=True)
    assert n2 == [1, 1, 1, 1], n2
    assert abs(info2["AAoI"] - 24.0) < 1e-6, info2["AAoI"]

    # 2. 走廊共线拓扑（共线往返顺路）：即使完全等权，AGE 也应主动折返多访中心点把等权 AAoI 压低
    corridor = [(0, 0), (100, 0), (200, 0), (300, 0)]
    Dc = dmat(corridor)
    seq_c_eq, _, _ = eq_route(corridor, [200.0] * 4, 10.0, 2.0, quick=True)
    aa_eq_c = schedule(seq_c_eq, Dc, 10.0, 2.0, 4)["AAoI"]
    seq_c_age, n_c_age, info_c = shortest_cycle(corridor, [200.0] * 4, 10.0, 2.0, quick=True)
    assert info_c["AAoI"] < aa_eq_c - 1.0, (info_c["AAoI"], aa_eq_c)
    assert max(n_c_age) >= 2, n_c_age

    # 3. 异构重要度权重：高权重点自动加密访问，W_AAoI 严格优于等权环
    A_skew = [35.0, 200.0, 200.0, 200.0]
    w_skew = derive_weights(4, A_max=A_skew)
    w_eq_val = schedule(seq, D, 10.0, 2.0, 4, weights=w_skew)["W_AAoI"]
    seq3, n3, info3 = shortest_cycle(poi, A_skew, 10.0, 2.0, quick=True)
    assert n3[0] >= 2 and info3["W_AAoI"] < w_eq_val, (n3, info3["W_AAoI"], w_eq_val)

    # 4. 穷举校验（等权 4 点）
    c_bf, _ = brute_force(poi, [1] * 4, A_eq, 10.0, 2.0)
    c_ls = make_cost(D, A_eq, 10.0, 2.0)(seq2)
    assert abs(c_bf - c_ls) < 1e-6, (c_bf, c_ls)

    print("selftest OK")
    print("  等权方阵: T=%.1f AAoI=%.2f (无负优化)" % (info2["T"], info2["AAoI"]))
    print("  等权走廊: EQ=%.2f -> AGE=%.2f (n=%s)" % (aa_eq_c, info_c["AAoI"], n_c_age))
    print("  异构权重: EQ W_AAoI=%.2f -> AGE W_AAoI=%.2f (n=%s)" %
          (w_eq_val, info3["W_AAoI"], n3))


if __name__ == "__main__":
    _selftest()
