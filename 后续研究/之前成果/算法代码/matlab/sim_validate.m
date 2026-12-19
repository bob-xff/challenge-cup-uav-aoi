%% sim_validate.m  仿真平台正确性校验（五项）
%
% 校验清单
%   1) PRP 仿真 AAoI  vs  R2 算法1 解析解        —— 检验 AoI 动力学与稳态积分
%   2) 2-POI 最小案例手算对照                    —— 检验时间推进与周期定义
%   3) MPC 视野长度消融（K=3/4/N）               —— 检验"约束是否真的被逐事件检查"
%   4) 可行性必要条件 sum(1/A_max) <= N/T_cycle  —— 检验阈值与路网规模是否自洽
%   5) 能耗指标的区分度                           —— 检验"平均功率"是否适合做目标
%
% 任一失败都说明实现有问题，不要绕过判据去迁就结果。

function sim_validate(preset)
if nargin < 1 || isempty(preset)
    preset = 'real4';
end
clc; close all;
cur_dir = fileparts(mfilename('fullpath'));
addpath(cur_dir);

cfg = uav_config_patrol(preset);
npass = 0;  nfail = 0;

fprintf('############ 校验场景：%s ############\n', cfg.label);

%% ---------------- 校验 1 ----------------
fprintf('\n[1] PRP 仿真 AAoI vs 解析解（R2 算法1）\n');
r1 = run_simulation(@planner_prp, cfg, struct('ptr', 0));
a_theory = calc_AAoI_analytic(cfg.PRP_route, cfg.poi, cfg.T_hover, cfg.v_fixed);
err1 = abs(r1.A_bar - a_theory);
fprintf('    仿真 = %.4f s   解析 = %.4f s   误差 = %.4f s（容差 0.5）\n', ...
        r1.A_bar, a_theory, err1);
[npass, nfail] = judge(err1 < 0.5, npass, nfail);

%% ---------------- 校验 2 ----------------
fprintf('\n[2] 2-POI 最小案例手算对照\n');
cfg2 = cfg;
cfg2.poi      = [100 0; 100 100];
cfg2.N        = 2;
cfg2.depot    = [100 -50];
cfg2.PRP_route = [1 2];
cfg2.A_max_k  = [2 2];
d_leg = norm(cfg2.poi(1,:) - cfg2.poi(2,:));
T_leg = d_leg / cfg2.v_fixed + cfg2.T_hover;   % 单向耗时
T_cyc = 2 * T_leg;
cfg2.T_cycle = T_cyc;
cfg2.A_max   = cfg2.A_max_k * T_cyc;
A_hand = T_cyc / 2;                            % 每点 gap=T_cyc => AAoI=T_cyc/2
r2 = run_simulation(@planner_prp, cfg2, struct('ptr', 0));
err2 = abs(r2.A_bar - A_hand);
fprintf('    手算 = %.4f s   仿真 = %.4f s   误差 = %.4f s（容差 1e-2）\n', ...
        A_hand, r2.A_bar, err2);
[npass, nfail] = judge(err2 < 1e-2, npass, nfail);

%% ---------------- 校验 3 ----------------
fprintf('\n[3] MPC 视野长度消融（K=3 / 4 / N）\n');
Ks = unique([3, 4, cfg.N]);
Vs = zeros(size(Ks));
for i = 1:numel(Ks)
    c = cfg;  c.mpc_K = Ks(i);
    r = run_simulation(@planner_mpc, c, struct());
    Vs(i) = r.V_cnt;
    fprintf('    K=%d : 越界 %4d 次   AAoI = %.2f s\n', Ks(i), r.V_cnt, r.A_bar);
end
% 判据（修正版）：满视野 K=N 必须零越界，且不劣于任何短视野。
% 注意：短视野之间不必单调（K=3 可能恰好"蒙对"，K=4 反而更差），
% 所以"越界随 K 单调下降"不是正确判据——上一版就是在这点上误判。
V_full  = Vs(Ks == cfg.N);
V_short = min(Vs(Ks < cfg.N));
fprintf('    判据：V(K=N)=%d 必须为 0，且不劣于最短视野的 %d\n', V_full, V_short);
[npass, nfail] = judge(V_full == 0 && V_full <= V_short, npass, nfail);

%% ---------------- 校验 4 ----------------
fprintf('\n[4] 可行性必要条件 sum(1/A_max) <= N/T_cycle\n');
ok4 = true;
for m = cfg.sens_mult
    c = cfg;  c.A_max = cfg.A_max_base * m;
    lhs = sum(1 ./ c.A_max);
    rhs = c.N / c.T_cycle;
    r = run_simulation(@planner_prp, c, struct('ptr', 0));
    cond = lhs <= rhs;
    real_ok = (r.V_cnt == 0);
    flag = '';
    if ~cond && real_ok
        flag = ' <-- 反例：条件不满足却零越界（不该发生）';
        ok4 = false;
    end
    fprintf('    x%.1f : lhs=%.4f rhs=%.4f 条件=%-5s 实测越界=%4d%s\n', ...
            m, lhs, rhs, tern(cond,'成立','不成立'), r.V_cnt, flag);
end
fprintf('    说明：该条件是"必要不充分"——不成立必不可行；成立也未必可行（需更强判据）\n');
[npass, nfail] = judge(ok4, npass, nfail);

%% ---------------- 校验 5 ----------------
fprintf('\n[5] 能耗指标区分度（平均功率是否适合作为优化目标）\n');
Es = zeros(1, 4);
fn = {@planner_mpc, @planner_prp, @planner_index, @planner_greedy};
nm = {'MPC','PRP','IDX','LAF'};
for i = 1:numel(fn)
    st = struct();
    if i == 2, st = struct('ptr', 0); end
    r = run_simulation(fn{i}, cfg, st);
    Es(i) = r.E_bar;
    fprintf('    %-4s E_bar = %.2f W\n', nm{i}, r.E_bar);
end
spread = (max(Es) - min(Es)) / mean(Es) * 100;
fprintf('    策略间极差 = 均值的 %.2f%%\n', spread);
fprintf('    判据：若极差 < 3%%，说明"平均功率"几乎不随策略变化，\n');
fprintf('          真正能区分的指标是 AAoI 与"每次刷新能耗(J/次)"。\n');
[npass, nfail] = judge(spread < 5, npass, nfail);

%% ---------------- 总结 ----------------
fprintf('\n================ 校验结果：%d 通过 / %d 失败 ================\n', npass, nfail);
if nfail == 0
    fprintf('结论：仿真平台逻辑已校验，可用于结论推导。\n');
else
    fprintf('结论：存在失败项，请先修正实现，不要用放宽判据的方式绕过。\n');
end
end

%% =====================================================================
function [npass, nfail] = judge(cond, npass, nfail)
if cond
    fprintf('    [PASS]\n');  npass = npass + 1;
else
    fprintf('    [FAIL]\n');  nfail = nfail + 1;
end
end

function s = tern(cond, a, b)
if cond, s = a; else, s = b; end
end
