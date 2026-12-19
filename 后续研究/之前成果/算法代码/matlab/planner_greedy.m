function [target, v_fly, state] = planner_greedy(t, last_visit, pos_uav, cfg, state) %#ok<INUSD>
% PLANNER_GREEDY  最高年龄优先（Largest-Age-First, LAF）——弱基线
%
% 行为：每步选当前瞬时 AoI 最大的路口，完全不考虑航程与能耗。
%
% 文献依据（这正是它的学名）：
%   Kadota, Sinha, Uysal-Biyikoglu, Singh, Modiano,
%   "Scheduling Policies for Minimizing Age of Information in Broadcast
%    Wireless Networks", IEEE/ACM Trans. Networking, 27(4), 2019.
%   该文证明：在**对称网络**中，"选当前年龄最大的客户端"这一贪心规则是最优的。
%
% 但必须注明前提不成立：该定理假定所有客户端同时可选、切换开销为零；
% 本场景服务一个路口需要飞过去（切换开销巨大），因此 LAF 只是**弱参照**，
% 不能当作强对岸。强对岸请用 PRP（周期最优）或 PRPo（离线最优恒速）。

lv = last_visit;
lv(isinf(lv)) = 0;
[~, target] = max(t - lv);
v_fly = cfg.v_fixed;
end
