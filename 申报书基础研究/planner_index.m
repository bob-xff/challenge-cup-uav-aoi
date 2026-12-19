function [target, v_fly, state] = planner_index(t, last_visit, pos_uav, cfg, state) %#ok<INUSD>
% PLANNER_INDEX  一步前瞻索引贪心（距离感知基线）
%
% 索引定义：
%     score_i = ( A_i(t) + d_i / v ) / A_max_i
% 取 score 最大者为下一目标。分子是"当前年龄 + 往返该点所需航时"，
% 分母用各路口自己的容忍阈值归一化 —— 既感知陈旧程度，也感知航程代价，
% 因此比距离盲的 LAF 更强，是"非优化类方法"里更公平的对手。
%
% 注意：本策略不含长期规划，实测在紧约束下会越界（见 data/sensitivity.csv），
%       这是"贪心类方法的固有缺陷"的直接证据，不是仿真错误。

N   = cfg.N;
poi = cfg.poi;
A   = cfg.A_max;
v   = cfg.v_max;

lv = last_visit;
lv(isinf(lv)) = 0;

best_score = -inf;
target = 1;
for i = 1:N
    d = norm(pos_uav - poi(i, :));
    s = (t - lv(i) + d / v) / A(i);
    if s > best_score + 1e-12
        best_score = s;
        target = i;
    end
end
v_fly = cfg.v_fixed;
end
