function A_bar = calc_AAoI_analytic(R, poi, T_hover, v_fixed)
% CALC_AAOI_ANALYTIC  R2算法1改写：离散POI周期路线的理论稳态AAoI（解析解）
% 用途：仿真代码校验——PRP仿真得到的稳态AAoI应与此解析值接近（浮点误差内）
% 原理：
%   周期路线 R 长度 L，每轮循环时间 T_cycle；
%   路口 i 每轮被访问若干次，相邻两次访问间隔为 gap_j；
%   AoI锯齿波形：每个 gap 内从 0 线性涨到 gap，三角形面积 = gap^2 / 2；
%   单路口稳态AAoI = (1/T_cycle) * Σ_j (gap_j^2 / 2)；
%   系统AAoI = 对所有路口取平均。
% 输入：
%   R        - 周期路线，1xL 路口索引数组（如 [1,3,2,5,4,6]）
%   poi      - Nx2 路口坐标
%   T_hover  - 单次悬停时长 (s)
%   v_fixed  - 固定巡航速度 (m/s)
% 输出：
%   A_bar    - 系统稳态平均AoI (s)

L = length(R);
N = size(poi, 1);
% 闭合路线：R(L) -> R(1)
R_ext = [R, R(1)];

% 计算单轮周期时间 T_cycle
T_cycle = 0;
for k = 1:L
    d = norm(poi(R_ext(k), :) - poi(R_ext(k+1), :));
    T_cycle = T_cycle + d / v_fixed + T_hover;
end

% 对每个路口，找其在周期内被访问的时刻，计算间隔gap
% 访问时刻（周期内相对起点）
visit_time = zeros(1, L);
t_acc = 0;
for k = 1:L
    d = norm(poi(R_ext(k), :) - poi(R_ext(k+1), :));
    t_acc = t_acc + d / v_fixed + T_hover;
    visit_time(k) = t_acc;   % 到达并完成 R(k) 拍摄的时刻（周期内）
end

A_bar_i = zeros(1, N);
for i = 1:N
    % 路口i在周期内被访问的时刻（相对周期起点），并加上上一轮最后一次访问（visit_time(last)-T_cycle）
    idx = find(R == i);
    times = visit_time(idx);
    % 加上前一周期的对应访问时刻（times - T_cycle）
    times = [times - T_cycle, times];
    times = sort(times);
    gaps = diff(times);  % 相邻访问间隔
    % 三角形面积求和 / T_cycle
    A_bar_i(i) = sum(gaps.^2 / 2) / T_cycle;
end

A_bar = mean(A_bar_i);
end
