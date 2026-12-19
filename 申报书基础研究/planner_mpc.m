function [target, v_fly, state] = planner_mpc(t, last_visit, pos_uav, cfg, state)
% PLANNER_MPC  滚动时域规划器（主方案）：访问序列 + 航速 联合决策
%
% 相对上一版修正的四个实质缺陷：
%   1) 【约束只在序列末端查一次】-> 改为逐事件检查所有路口的峰值 AoI。
%      上一版 MPC 会一路贴着阈值骑线，任何扰动都会越界（实测 corridor6 越界 117 次）。
%   2) 【用绝对能耗给不同长度序列打分】-> 序列越长能耗必然越大，结果永远选 1 步，
%      退化成近视贪心。本版固定枚举满长度 K_max=N 步，长度一致才可比。
%   3) 【T_h 是死参数】-> 本版真正用于截断过长的候选序列。
%   4) 【变速缺位】-> 平均功率在 12~13 m/s 附近最低，本版在可行航速中选平均功率最小者。
%
% 输入：t, last_visit(1xN), pos_uav(1x2), cfg, state
% 输出：target 下一目标路口, v_fly 该航段速度, state 持久状态（MPC 无状态）

N   = cfg.N;
poi = cfg.poi;
K   = cfg.mpc_K;
T_h = cfg.T_h;

% 未访问(-inf)按 0 处理，避免 inf 污染数值
lv = last_visit;
lv(isinf(lv)) = 0;

% 排除当前所在 POI（避免 d=0 的原地空转动作）
dist_to_poi = zeros(1, N);
for i = 1:N
    dist_to_poi(i) = norm(poi(i,:) - pos_uav);
end
[min_d, cur] = min(dist_to_poi);
exclude = 0;
if min_d < 1e-6
    exclude = cur;
end

% 候选序列：N 的全排列取前 K 列再去重 => 全部"有序 K 元不重复序列"
P    = perms(1:N);
seqs = unique(P(:, 1:K), 'rows');
nseq = size(seqs, 1);

best_seq = [];
best_inf = true; best_vio = inf; best_energy = inf; best_ratio = inf;

for r = 1:nseq
    seq = seqs(r, :);
    if seq(1) == exclude
        continue;
    end
    [t_end, energy, vio, ratio] = eval_seq(seq, t, lv, pos_uav, cfg, cfg.v_max);
    if t_end - t > T_h
        continue;                      % 预测时域截断（修 3）
    end
    infeas = vio > 1e-9;
    if isempty(best_seq) || is_better(infeas, vio, energy, ratio, ...
                                     best_inf, best_vio, best_energy, best_ratio)
        best_seq = seq;
        best_inf = infeas; best_vio = vio; best_energy = energy; best_ratio = ratio;
    end
end

if isempty(best_seq)
    [~, target] = max(t - lv);
    v_fly = cfg.v_max;
    return;
end

% ---- 航速寻优（修 4）----
% 目标是最小化"长期平均功率"：悬停远贵于巡航，飞慢可降低悬停占比。
v_fly   = cfg.v_max;
pw_best = inf;
for vv = cfg.v_grid
    [te, en, vio2, ~] = eval_seq(best_seq, t, lv, pos_uav, cfg, vv);
    if vio2 <= 1e-9
        pw = en / (te - t);
        if pw < pw_best
            pw_best = pw;
            v_fly   = vv;
        end
    end
end

target = best_seq(1);
end

% =====================================================================
% 子函数
% =====================================================================
function [t_end, energy, vio, max_ratio] = eval_seq(seq, t0, lv0, pos0, cfg, v)
% 逐事件检查峰值 AoI（修 1）。vio 为超额时长总和，仅用于不可行时的排序。
N    = cfg.N;
poi  = cfg.poi;
A    = cfg.A_max;
Th   = cfg.T_hover;
e_h  = Th * P_rotor(0, cfg);

t = t0;  pos = pos0;  lv = lv0;
energy = 0;  vio = 0;

for k = 1:numel(seq)
    idx = seq(k);
    d   = norm(pos - poi(idx, :));
    energy = energy + cruise_energy(d, v, cfg) + e_h;
    t_new  = t + d / v + Th;
    for i = 1:N
        age = t_new - lv(i);
        if age > A(i)
            vio = vio + (age - A(i));
        end
    end
    lv(idx) = t_new;
    t   = t_new;
    pos = poi(idx, :);
end

t_end     = t;
max_ratio = max((t - lv) ./ A);
end

function tf = is_better(i1, v1, e1, r1, i2, v2, e2, r2)
% 三级字典序比较：可行性 > 能耗 > 末端新鲜度
if i1 ~= i2
    tf = i1 < i2;  return;
end
if abs(v1 - v2) > 1e-6
    tf = v1 < v2;  return;
end
if abs(e1 - e2) > 1e-3
    tf = e1 < e2;  return;
end
tf = r1 < r2 - 1e-9;
end
