%% main.m  离散路口 POI 无人机无限持续巡检仿真（主入口）
%
% 用法：
%   main                 % 默认：经典四路口路网
%   main('corridor6')    % 六路口弯曲公路（原始场景）
%
% 产出：控制台五策略指标汇总 + 5 张结果图 + 阈值敏感性扫描
%
% 策略清单（由弱到强）：
%   MPC  : 滚动时域（序列+航速联合决策）—— 提案
%   PRP  : 固定周期路线 + 恒速 15 m/s  —— 基线（R2 F1）
%   PRPo : 固定周期路线 + 离线最优恒速 —— 最严苛基线（防止"变速打定速"的不公平）
%   IDX  : 一步前瞻索引贪心（距离感知）—— 非优化类强基线
%   LAF  : 最高年龄优先（原 Greedy）—— 弱基线（Kadota 2019）
%
% 注意：已在 MATLAB R2024b 实跑通过，结果与 Python 参考实现（py/）逐位一致；
%       数值以 data/metrics.csv 为准。

function main(preset)

if nargin < 1 || isempty(preset)
    preset = 'real4';
end
clc; close all;
cur_dir = fileparts(mfilename('fullpath'));
addpath(cur_dir);

cfg = uav_config_patrol(preset);
rng(2024);

fprintf('================ 场景：%s =================\n', cfg.label);
fprintf('路口数 N = %d，最短闭环 %.1f m，周期 T_cycle = %.2f s\n', ...
        cfg.N, cfg.route_len, cfg.T_cycle);
fprintf('阈值 A_max = [%s] s\n', num2str(cfg.A_max, '%.1f  '));
lhs = sum(1 ./ cfg.A_max);
rhs = cfg.N / cfg.T_cycle;
fprintf('可行性必要条件 sum(1/A_max)=%.4f  vs  N/T_cycle=%.4f  ->  %s\n', ...
        lhs, rhs, tern(lhs <= rhs, '可能可行', '必然不可行'));

%% ================= 1. 五策略仿真 =================
strategies = {'MPC', 'PRP', 'PRPo', 'IDX', 'LAF'};
nS = numel(strategies);
results = cell(1, nS);

for s = 1:nS
    name = strategies{s};
    fprintf('\n---- 运行策略：%s ----\n', name);
    switch name
        case 'MPC',  r = run_simulation(@planner_mpc,   cfg, struct());
        case 'PRP',  r = run_simulation(@planner_prp,   cfg, struct('ptr', 0));
        case 'PRPo', r = run_prpo(cfg);
        case 'IDX',  r = run_simulation(@planner_index, cfg, struct());
        case 'LAF',  r = run_simulation(@planner_greedy,cfg, struct());
    end
    r.name = name;
    results{s} = r;
    fprintf('  E_bar=%.2f W   A_bar=%.2f s   V=%d   每次刷新能耗=%.0f J', ...
            r.E_bar, r.A_bar, r.V_cnt, r.E_per_update);
    if ~isnan(r.v_mean)
        fprintf('   平均航速=%.2f m/s', r.v_mean);
    end
    fprintf('\n');
end

%% ================= 2. 汇总表 =================
fprintf('\n============== 五策略稳态指标汇总 ==============\n');
fprintf('%-6s %11s %11s %9s %15s %10s\n', '策略', '能耗(W)', 'AAoI(s)', '越界', 'J/次刷新', '均速(m/s)');
for s = 1:nS
    fprintf('%-6s %11.2f %11.2f %9d %15.0f %10.2f\n', results{s}.name, ...
            results{s}.E_bar, results{s}.A_bar, results{s}.V_cnt, ...
            results{s}.E_per_update, results{s}.v_mean);
end

%% ================= 3. 绘图 =================
plot_network(cfg);
plot_aoi(results, cfg);
plot_compare(results, cfg);
plot_tradeoff(results, cfg);

%% ================= 4. 阈值敏感性 =================
fprintf('\n========== 敏感性扫描：A_max 倍率 ==========\n');
mults = cfg.sens_mult;
E = nan(numel(mults), nS);  A = nan(numel(mults), nS);  V = nan(numel(mults), nS);

for m = 1:numel(mults)
    cfg_s = cfg;
    cfg_s.A_max = cfg.A_max_base * mults(m);
    for s = 1:nS
        switch strategies{s}
            case 'MPC',  r = run_simulation(@planner_mpc,   cfg_s, struct());
            case 'PRP',  r = run_simulation(@planner_prp,   cfg_s, struct('ptr', 0));
            case 'PRPo', r = run_prpo(cfg_s);
            case 'IDX',  r = run_simulation(@planner_index, cfg_s, struct());
            case 'LAF',  r = run_simulation(@planner_greedy,cfg_s, struct());
        end
        E(m, s) = r.E_bar;  A(m, s) = r.A_bar;  V(m, s) = r.V_cnt;
    end
    fprintf('  x%.1f : E=[%s] W  V=[%s]\n', mults(m), ...
            num2str(E(m, :), '%.1f '), num2str(V(m, :), '%d '));
end

plot_sensitivity(mults, E, A, V, strategies, cfg);
fprintf('\n仿真完成。图已保存到 figures/matlab/（不覆盖 Python 交付图）。\n');
end

%% =====================================================================
%% 辅助函数
%% =====================================================================
function r = run_prpo(cfg)
% PRP + 离线最优恒速：在候选恒速中取"零越界且稳态能耗最低"者
best = [];  bestE = inf;
for v = cfg.v_grid
    c2 = cfg;  c2.v_fixed = v;
    rr = run_simulation(@planner_prp, c2, struct('ptr', 0));
    if rr.V_cnt == 0 && rr.E_bar < bestE
        bestE = rr.E_bar;  best = rr;  best.v_mean = v;
    end
end
if isempty(best)
    best = run_simulation(@planner_prp, cfg, struct('ptr', 0));
end
r = best;
end

function s = tern(cond, a, b)
if cond, s = a; else, s = b; end
end

function plot_network(cfg)
figure('Name', '路网与周期路线', 'Color', 'w'); hold on; grid on;
R = cfg.PRP_route;
path = cfg.poi([R, R(1)], :);
plot(path(:,1), path(:,2), '-', 'Color', [0.11 0.62 0.46], 'LineWidth', 1.8);
plot(cfg.poi(:,1), cfg.poi(:,2), 'o', 'MarkerSize', 9, ...
     'MarkerFaceColor', [0.09 0.37 0.65], 'MarkerEdgeColor', 'w');
plot(cfg.depot(1), cfg.depot(2), 's', 'MarkerSize', 10, ...
     'MarkerFaceColor', [0.60 0.24 0.11], 'MarkerEdgeColor', 'w');
% 先给坐标轴留白，标注才放得下
axis equal;
xl = xlim;  yl = ylim;
pad = 0.20 * max(range(cfg.poi(:,1)), range(cfg.poi(:,2)));
xlim(xl + [-pad pad]);  ylim(yl + [-pad pad]);

% 标注按象限斜向放置，避免压住航线与坐标轴刻度（与 Python 版一致）
xc = (min(cfg.poi(:,1)) + max(cfg.poi(:,1))) / 2;
yc = (min(cfg.poi(:,2)) + max(cfg.poi(:,2))) / 2;
span = max(range(cfg.poi(:,1)), range(cfg.poi(:,2)));
for i = 1:cfg.N
    x = cfg.poi(i,1);  y = cfg.poi(i,2);
    if x < xc, ha = 'right'; dx = -0.045 * span; else, ha = 'left'; dx = 0.045 * span; end
    if y >= yc, va = 'bottom'; dy = 0.035 * span; else, va = 'top'; dy = -0.035 * span; end
    text(x + dx, y + dy, sprintf('路口%d  A_{max}=%.0f s', i, cfg.A_max(i)), ...
         'HorizontalAlignment', ha, 'VerticalAlignment', va, 'FontSize', 8);
end
xlabel('x (m)'); ylabel('y (m)');
title(sprintf('%s：最短周期路线 %.0f m，T_{cycle}=%.1f s', ...
      cfg.label, cfg.route_len, cfg.T_cycle));
hold off;
saveas(gcf, fullfile(figdir(), 'fig1_network_map.png'));
end

function plot_aoi(results, cfg)
r = results{1};   % MPC
figure('Name', 'AoI 锯齿时序', 'Color', 'w');
if isempty(r.t_log), return; end
sel = r.t_log <= r.t_log(1) + 300;
t = r.t_log(sel);  Ashow = r.A_log(sel, :);

subplot(2,1,1); hold on; grid on;
cols = lines(cfg.N);
for i = 1:cfg.N
    plot(t, Ashow(:,i), 'Color', cols(i,:), 'LineWidth', 1.3);
    yline(cfg.A_max(i), '--', 'Color', cols(i,:));
end
xlabel('t (s)'); ylabel('A_i(t) (s)');
title('MPC：各路口 AoI 锯齿（虚线为各自阈值）');

subplot(2,1,2); hold on; grid on;
for s = [1 2 4]    % MPC / PRP / IDX
    rr = results{s};
    sel2 = rr.t_log <= rr.t_log(1) + 300;
    m = max(rr.A_log(sel2, :) ./ cfg.A_max, [], 2);
    plot(rr.t_log(sel2), m, 'LineWidth', 1.5);
end
yline(1, '--r', 'LineWidth', 1.2);
xlabel('t (s)'); ylabel('max_i A_i / A^{max}_i');
title('归一化最陈旧度：穿过 1.0 即越界');
nm = cellfun(@(x) x.name, results([1 2 4]), 'UniformOutput', false);
legend(nm{:}, 'Location', 'best');
saveas(gcf, fullfile(figdir(), 'fig2_aoi_timeseries.png'));
end

function plot_compare(results, cfg) %#ok<INUSD>
nS = numel(results);
E  = cellfun(@(x) x.E_bar, results);
A  = cellfun(@(x) x.A_bar, results);
V  = cellfun(@(x) x.V_cnt, results);
Eu = cellfun(@(x) x.E_per_update, results);
names = cellfun(@(x) x.name, results, 'UniformOutput', false);

figure('Name', '五策略对比', 'Color', 'w');
subplot(2,2,1); bar(E);  set(gca,'XTickLabel',names); ylabel('能耗 (W)');
title('稳态平均功率');  grid on;
subplot(2,2,2); bar(A);  set(gca,'XTickLabel',names); ylabel('AAoI (s)');
title('稳态信息年龄');  grid on;
subplot(2,2,3); bar(V);  set(gca,'XTickLabel',names); ylabel('越界次数');
title('峰值 AoI 越界次数（0 才可行）');  grid on;
subplot(2,2,4); bar(Eu); set(gca,'XTickLabel',names); ylabel('J / 次刷新');
title('每次刷新能耗');  grid on;
sgtitle('五策略稳态性能对比');
saveas(gcf, fullfile(figdir(), 'fig3_compare.png'));
end

function plot_tradeoff(results, cfg) %#ok<INUSD>
figure('Name', '能耗-新鲜度权衡', 'Color', 'w'); hold on; grid on;
for s = 1:numel(results)
    r = results{s};
    if r.V_cnt == 0
        plot(r.E_bar, r.A_bar, 'o', 'MarkerSize', 9, 'LineWidth', 1.5);
    else
        plot(r.E_bar, r.A_bar, 'x', 'MarkerSize', 11, 'LineWidth', 2);
    end
    text(r.E_bar, r.A_bar + 1.2, r.name, 'HorizontalAlignment', 'center', 'FontSize', 9);
end
xlabel('稳态平均功率 (W)  ->  越左越省电');
ylabel('稳态 AAoI (s)  ->  越下越新鲜');
title('能耗-新鲜度权衡（o=可行，x=越界不可行）');
hold off;
saveas(gcf, fullfile(figdir(), 'fig5_tradeoff.png'));
end

function plot_sensitivity(mults, E, A, V, strategies, cfg)
figure('Name', '阈值敏感性', 'Color', 'w');
subplot(1,3,1); hold on; grid on;
plot(mults, E, '-o', 'LineWidth', 1.5); xlabel('阈值倍率'); ylabel('能耗 (W)');
title('阈值-能耗');
m_star = sum(1 ./ cfg.A_max_k) / cfg.N;
yl = ylim; plot([m_star m_star], yl, '--r');
subplot(1,3,2); hold on; grid on;
plot(mults, A, '-o', 'LineWidth', 1.5); xlabel('阈值倍率'); ylabel('AAoI (s)');
title('阈值-新鲜度');
subplot(1,3,3); hold on; grid on;
plot(mults, V, '-o', 'LineWidth', 1.5); xlabel('阈值倍率'); ylabel('越界次数');
title('阈值-可行性');
legend(strategies, 'Location', 'northeast');
sgtitle(sprintf('峰值 AoI 阈值敏感性（红虚线 = 容量临界 %.2f）', m_star));
saveas(gcf, fullfile(figdir(), 'fig4_sensitivity.png'));
end

function d = figdir()
% FIGDIR  作图输出目录：figures/matlab/（避免覆盖 Python 版交付图）
d = fullfile(fileparts(mfilename('fullpath')), 'figures', 'matlab');
if ~exist(d, 'dir'), mkdir(d); end
end
