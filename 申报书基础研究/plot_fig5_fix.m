function plot_fig5_fix()
% PLOT_FIG5_FIX  重绘「能耗—新鲜度权衡」图（figures/matlab/fig5_tradeoff.png）
%
% 修正原 plot_tradeoff 的绘图缺陷：
%   LAF 与 PRP 的指标逐位相同（LAF≡PRP，见 metrics.csv），两个 text 标签
%   被画在同一坐标上，渲染成一团黑块，图不可读。
% 本版按策略分配固定标签偏移，并把可行点连成前沿折线。
%
% 数据源：data/metrics.csv（real4 场景），不重新仿真，秒级完成。
% 用法：plot_fig5_fix

cur = fileparts(mfilename('fullpath'));
outdir = fullfile(cur, 'figures', 'matlab');
if ~exist(outdir, 'dir'), mkdir(outdir); end

order = {'MPC', 'PRP', 'PRPo', 'IDX', 'LAF'};
E = zeros(1, numel(order));
A = zeros(1, numel(order));
V = zeros(1, numel(order));

csvf = fullfile(cur, 'data', 'metrics.csv');
if exist(csvf, 'file')
    T = readtable(csvf, 'Encoding', 'UTF-8');
    T = T(strcmp(T.preset, 'real4'), :);
    for k = 1:numel(order)
        row = T(strcmp(T.strategy, order{k}), :);
        E(k) = row.E_bar(1);  A(k) = row.A_bar(1);  V(k) = row.V(1);
    end
else
    % 兜底：data/metrics.csv 缺失时用硬编码值（与 csv 一致）
    E = [124.684914 126.990421 125.164375 126.324607 126.990421];
    A = [49.332767  45.090955  48.037439  53.996305  45.090955];
    V = [0 0 0 111 0];
end

% ---- 标签偏移表：[dx dy ha]  行序必须与 order 一致 ----
off = { ...
    0.10,  0.95, 'left';    % 1 MPC
   -0.12,  1.05, 'right';   % 2 PRP
    0.10, -0.95, 'left';    % 3 PRPo
    0.00,  0.95, 'center';  % 4 IDX
    0.00,  0.00, 'center'}; % 5 LAF（标签为空，占位）

figure('Color', 'w', 'Position', [100 100 820 560]); hold on; grid on;

% 可行点前沿（最小能耗 → 最新鲜）
feas = find(V == 0);
[~, ord] = sort(E(feas));
feas = feas(ord);
plot(E(feas), A(feas), '--', 'Color', [0.55 0.55 0.55], 'LineWidth', 1.2);

for k = 1:numel(order)
    if V(k) == 0
        plot(E(k), A(k), 'o', 'MarkerSize', 10, 'LineWidth', 1.6, ...
             'MarkerFaceColor', [0.85 0.92 1.00], 'MarkerEdgeColor', [0.06 0.32 0.55]);
    else
        plot(E(k), A(k), 'x', 'MarkerSize', 13, 'LineWidth', 2.2, ...
             'Color', [0.45 0.15 0.55]);
    end
    switch order{k}
        case 'MPC',  lbl = 'MPC';
        case 'PRP',  lbl = 'PRP ≡ LAF';
        case 'LAF',  lbl = '';
        case 'PRPo', lbl = 'PRPo';
        otherwise,   lbl = sprintf('IDX（越界 %d 次）', V(k));
    end
    if ~isempty(lbl)
        text(E(k) + off{k,1}, A(k) + off{k,2}, lbl, ...
             'HorizontalAlignment', off{k,3}, 'VerticalAlignment', 'middle', ...
             'FontSize', 10);
    end
end

% 角落注记：说明重合原因与前沿方向
text(124.28, 43.35, ...
     ['PRP 与 LAF 两点逐位重合：对称环网上"最高年龄优先"退化为周期轮转', ...
      newline, '虚线 = 可行点前沿：MPC 最省电、PRP 最新鲜、PRPo 居中，互不支配'], ...
     'HorizontalAlignment', 'left', 'VerticalAlignment', 'bottom', ...
     'FontSize', 8.5, 'Color', [0.35 0.35 0.35]);

xlabel('稳态平均功率 (W)   ← 越左越省电');
ylabel('稳态 AAoI (s)   ← 越下越新鲜');
title('能耗—新鲜度权衡（real4，○ = 零越界可行，× = 越界不可行）');
xlim([124.2 127.7]); ylim([43.0 56.2]);
box on; hold off;

saveas(gcf, fullfile(outdir, 'fig5_tradeoff.png'));
fprintf('已重绘：%s\n', fullfile(outdir, 'fig5_tradeoff.png'));
end
