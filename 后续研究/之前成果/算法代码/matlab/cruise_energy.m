function E = cruise_energy(d, v, cfg)
% CRUISE_ENERGY  两点之间巡航飞行能耗 (J)
% 来源：R1 2.4节  E_m = P(v) * (d / v)
% 输入：
%   d   - 飞行距离 (m)
%   v   - 飞行速度 (m/s)，必须 > 0
%   cfg - 配置结构
% 输出：
%   E   - 该航段巡航能耗 (J)
if v <= 0
    error('cruise_energy: 飞行速度必须 > 0');
end
P = P_rotor(v, cfg);
E = P .* (d ./ v);
end
