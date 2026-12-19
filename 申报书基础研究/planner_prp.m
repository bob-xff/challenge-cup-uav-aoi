function [target, v_fly, state] = planner_prp(t, last_visit, pos_uav, cfg, state) %#ok<INUSD>
% PLANNER_PRP  固定周期闭环路线规划器（基线，对应 R2 的周期性巡逻策略 F1）
%
% 特性：路线与航速都离线固定，不做任何在线决策。
%       航速恒为 cfg.v_fixed（默认 15 m/s）——这是"基线"的定义，
%       若要允许它调速度，应使用 main.m 中的 PRPo（离线最优恒速）对照。
%
% 指针通过 state 结构体随返回值持久化。
% 上一版用全局变量存指针，但 MATLAB 参数按值传递，导致指针永远停在初值、
% 反复访问同一路口；此处改为显式返回状态。

R = cfg.PRP_route;
L = numel(R);
if isfield(state, 'ptr') && ~isempty(state.ptr)
    state.ptr = state.ptr + 1;
else
    state.ptr = 1;
end
target = R(mod(state.ptr - 1, L) + 1);
v_fly  = cfg.v_fixed;
end
