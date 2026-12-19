function result = run_simulation(planner_fh, cfg, planner_state)
% RUN_SIMULATION  事件驱动无限持续巡检仿真主循环
%
% 关键性质（不可破坏）：
%   1) 时间连续向前、永不重置 —— 对应"无限时长持续巡检"，不是 episode 仿真；
%   2) 只有"拍摄完成"才刷新被拍那一个路口的 last_visit；
%   3) 所有稳态指标只统计 t > T_warmup 的部分；
%   4) 稳态段用事件段闭式梯形积分：AoI 在段内严格线性，梯形积分即精确值，
%      既无离散化误差、也不需要高密度采样。
%
% 相对上一版的修正：
%   - 越界次数只在稳态段统计（与"稳态指标"口径一致；上一版从 t=0 起算，
%     把人工初始化的瞬态也算进去了）；
%   - 新增 E_per_update（每次刷新能耗，J/次）——因为"平均功率"几乎不随策略变化，
%     真正能区分策略的是"一次刷新要花多少焦耳"；
%   - 记录实际执行航速 v_log，便于核查 MPC 是否真的在变速。
%
% 输入：planner_fh 规划器句柄 @planner_xxx，cfg 配置，planner_state 规划器持久状态
% 输出：result 结构体（见文件末尾字段说明）

N       = cfg.N;
poi     = cfg.poi;
A_max   = cfg.A_max;
T_sim   = cfg.T_sim;
T_warm  = cfg.T_warmup;
T_hover = cfg.T_hover;

% ---------- 全局状态（永不重置） ----------
t          = 0;
pos_uav    = cfg.depot;
last_visit = -inf(1, N);
viol_steady = 0;
viol_all    = 0;

steady_E       = 0;             % 稳态段累计能耗 (J)
steady_int_A   = zeros(1, N);   % 稳态段各路口 AoI 时间积分
steady_updates = 0;             % 稳态段刷新次数
visits         = zeros(1, N);   % 稳态段各路口被访问次数
max_peak_ratio = 0;

t_log = [];
A_log = [];
v_log = [];

max_steps = 1e6;
step = 0;

while (t < T_sim) && (step < max_steps)
    step = step + 1;

    % 规划器决定"下一个路口 + 该航段速度"，state 必须接收回写
    [target, v_fly, planner_state] = planner_fh(t, last_visit, pos_uav, cfg, planner_state);

    d       = norm(pos_uav - poi(target, :));
    t_old   = t;
    t_new   = t + d / v_fly + T_hover;
    e_step  = cruise_energy(d, v_fly, cfg) + T_hover * P_rotor(0, cfg);

    % 未访问(-inf)按 0 处理：任务从 t=0 起算，AoI 本就该从 0 开始
    lv = last_visit;
    lv(isinf(lv)) = 0;

    % ---------- 越界统计：事件完成时刻的峰值（重置前一瞬） ----------
    % AoI 段内线性增长，峰值必在段末，因此逐事件检查即可覆盖全时域
    peak = t_new - lv;
    over = peak > A_max;
    viol_all = viol_all + sum(over);
    if t_new > T_warm
        viol_steady = viol_steady + sum(over);
        max_peak_ratio = max(max_peak_ratio, max(peak ./ A_max));
    end

    % ---------- 稳态段闭式积分 ----------
    if t_new > T_warm
        t0s = max(t_old, T_warm);
        dt  = t_new - t0s;
        if dt > 0
            steady_E = steady_E + e_step * dt / (t_new - t_old);
            A_start = t0s - lv;
            A_end   = t_new - lv;
            steady_int_A = steady_int_A + (A_start + A_end) / 2 * dt;
            steady_updates = steady_updates + 1;
            visits(target) = visits(target) + 1;

            A_after = t_new - lv;
            A_after(target) = 0;          % 拍摄完成即时刷新
            t_log(end+1, 1) = t_new;      %#ok<AGROW>
            A_log(end+1, :) = A_after;    %#ok<AGROW>
            v_log(end+1, 1) = v_fly;      %#ok<AGROW>
        end
    end

    % 拍摄完成，刷新目标路口，位置推进
    last_visit(target) = t_new;
    pos_uav = poi(target, :);
    t = t_new;
end

% ---------- 指标汇总 ----------
T_steady = t - T_warm;
result.E_bar       = NaN;
result.A_bar       = NaN;
result.A_bar_i     = NaN(1, N);
result.E_per_update = NaN;
result.peak_ratio  = max_peak_ratio;
result.V_cnt       = viol_steady;
result.V_cnt_all   = viol_all;
result.T_steady    = T_steady;
result.visits      = visits;
result.t_log       = t_log;
result.A_log       = A_log;
result.v_log       = v_log;
result.v_mean      = NaN;

if T_steady > 0
    result.E_bar        = steady_E / T_steady;                 % 稳态平均功率 W
    result.A_bar_i      = steady_int_A / T_steady;             % 各路口稳态 AAoI s
    result.A_bar        = mean(result.A_bar_i);                % 系统平均
    result.E_per_update = steady_E / max(steady_updates, 1);   % 每次刷新能耗 J
    if ~isempty(v_log)
        result.v_mean = mean(v_log);
    end
end
end
