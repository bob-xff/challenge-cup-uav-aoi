function P = P_rotor(V, cfg)
% P_ROTOR  旋翼无人机瞬时推进功耗 (W)
% 来源：R1高思华 2.4节；等价于Zeng闭式旋翼功耗模型
% 输入：
%   V   - 平飞速度 (m/s)，V=0 为悬停状态
%   cfg - 含旋翼参数的配置结构
% 输出：
%   P   - 旋翼推进功耗 (W)
P0 = cfg.P0; Pi = cfg.Pi; Utip = cfg.Utip; v0 = cfg.v0;
d0 = cfg.d0; rho = cfg.rho; s = cfg.s; A = cfg.A;

P = P0 .* (1 + 3 .* V.^2 ./ Utip^2) ...
  + Pi .* sqrt( sqrt(1 + V.^4 ./ (4 .* v0^4)) - V.^2 ./ (2 .* v0^2) ) ...
  + 0.5 .* d0 .* rho .* s .* A .* V.^3;
end
