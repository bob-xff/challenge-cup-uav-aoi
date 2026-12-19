function cfg = uav_config_patrol(preset)
% UAV_CONFIG_PATROL  离散路口 POI 无人机无限持续巡检：全部参数集中配置
%
% 用法：
%   cfg = uav_config_patrol();             % 默认：真实四路口（OSM 实测坐标）
%   cfg = uav_config_patrol('grid4');      % 理想 2×2 网格（400×300 m，对照用）
%   cfg = uav_config_patrol('corridor6');  % 六路口弯曲公路（原始交付场景）
%
% 相对上一版的关键改动：
%   1) A_max 不再手填固定值，改为按 A_max_i = k_i * T_cycle 派生。
%      原因：手填的 [80,90,100,85,95,110] s 全部小于最短闭环周期 119.9 s，
%      意味着"每小时重新拍一次每个路口"在物理上都做不到，约束必然不可行；
%   2) 新增 cfg.v_grid（MPC 可选航速档位）。悬停功耗 P(0)=168.5 W 明显高于
%      巡航 P(15)=123 W，因此平均功率在 12~13 m/s 附近最低，"飞慢一点"真能省电；
%   3) cfg.mpc_K 显式赋值为 N：滚动视野必须覆盖完整一圈，否则远端路口会被饿死。

if nargin < 1 || isempty(preset)
    preset = 'real4';
end
cfg.preset = preset;

switch lower(preset)
    case 'real4'
        % 真实路口：佛山禅桂片区 4 个相邻信号交叉口（OSM highway=traffic_signals 实测）
        % 围成一个约 313 m x 303 m 的街区；坐标为 WGS84 经纬度，按 西南→东南→东北→西北 排列
        cfg.label    = '真实四路口（佛山禅桂 · OSM 实测坐标）';
        cfg.latlon   = [23.0578939 113.1402287;    % 1 西南
                        23.0577777 113.1432906;    % 2 东南
                        23.0604951 113.1434124;    % 3 东北
                        23.0606147 113.1403463];   % 4 西北
        cfg.poi_name = {'路口1(西南)','路口2(东南)','路口3(东北)','路口4(西北)'};
        cfg.A_max_k  = [1.10 1.25 1.60 1.15];
        cfg.source   = 'OpenStreetMap highway=traffic_signals，抓取于 2026-10-31';
    case 'grid4'
        cfg.label    = '经典四路口路网（2×2 网格）';
        cfg.poi      = [0 0; 400 0; 400 300; 0 300];
        cfg.poi_name = {'路口1(西南)','路口2(东南)','路口3(东北)','路口4(西北)'};
        cfg.depot    = [200 150];
        cfg.A_max_k  = [1.10 1.25 1.60 1.15];
    case 'corridor6'
        cfg.label    = '六路口弯曲公路（原始场景）';
        cfg.poi      = [100 60; 250 180; 400 100; 550 240; 700 160; 850 300];
        cfg.poi_name = {'路口1','路口2','路口3','路口4','路口5','路口6'};
        cfg.depot    = [0 0];
        cfg.A_max_k  = [1.10 1.25 1.45 1.15 1.30 1.60];
    otherwise
        error('uav_config_patrol:unknownPreset', '未知预设：%s', preset);
end
%% ---------- 真实坐标场景：经纬度 -> 以机巢为原点的局部米制 ----------
if isfield(cfg, 'latlon')
    [cfg.poi, cfg.origin] = latlon2xy(cfg.latlon);
    cfg.depot = [0 0];          % 机巢置于四路口质心
end
cfg.N = size(cfg.poi, 1);

%% ---------- 运动与悬停 ----------
cfg.v_max   = 15;          % 最大飞行速度 (m/s)
cfg.v_fixed = 15;          % 基线固定巡航速度 (m/s)
cfg.v_grid  = 8:0.5:15;    % MPC 可选航速档位 (m/s)
cfg.T_hover = 2;           % 单次拍摄悬停时长 (s)

%% ---------- 旋翼功耗模型（R1 高思华 / Zeng 闭式） ----------
cfg.P0   = 79.86;   % 叶片剖面功率 W
cfg.Pi   = 88.63;   % 诱导功率 W
cfg.Utip = 120;     % 叶尖速度 m/s
cfg.v0   = 4.03;    % 悬停诱导速度 m/s
cfg.d0   = 0.3;     % 机身阻力比
cfg.rho  = 1.225;   % 空气密度 kg/m^3
cfg.s    = 0.05;    % 旋翼实度
cfg.A    = 0.503;   % 旋翼盘面积 m^2

%% ---------- 仿真时长 ----------
cfg.T_sim    = 8000;   % 总时长 (s)
cfg.T_warmup = 2000;   % 预热丢弃暂态 (s)，稳态指标只统计其后

%% ---------- 周期路线与阈值派生 ----------
cfg.PRP_route = tsp_route(cfg.poi);
n = numel(cfg.PRP_route);
L = 0;  acc = 0;
for k = 1:n
    d = norm(cfg.poi(cfg.PRP_route(k), :) - cfg.poi(cfg.PRP_route(mod(k, n) + 1), :));
    L   = L + d;
    acc = acc + d / cfg.v_fixed + cfg.T_hover;
end
cfg.route_len = L;
cfg.T_cycle   = acc;
cfg.A_max     = cfg.A_max_k * cfg.T_cycle;
cfg.A_max_base = cfg.A_max;    % 敏感性扫描的基准，勿改

%% ---------- MPC ----------
cfg.mpc_K = cfg.N;             % 视野覆盖完整一圈
cfg.T_h   = 3.5 * cfg.T_cycle; % 预测时域 (s)

%% ---------- 敏感性扫描 ----------
cfg.sens_mult = [0.6 0.8 1.0 1.2 1.5 2.0];
end

%% =====================================================================
function [xy, origin] = latlon2xy(latlon, origin)
% LATLON2XY  WGS84 经纬度 -> 局部切平面米制坐标
%   dy = R*dphi, dx = R*cos(phi0)*dlambda（研究尺度 < 1 km 时与 Haversine 差 < 0.5 m）
R = 6371000;
if nargin < 2 || isempty(origin)
    origin = mean(latlon, 1);
end
lat0 = origin(1) * pi / 180;
dy = R * (latlon(:, 1) - origin(1)) * pi / 180;
dx = R * cos(lat0) * (latlon(:, 2) - origin(2)) * pi / 180;
xy = [dx dy];
end
