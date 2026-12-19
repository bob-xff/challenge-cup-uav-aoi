function route = tsp_route(poi)
% TSP_ROUTE  最短 TSP 闭环路线（N<=8 穷举，否则最近邻启发式）
% 输入：poi  N x 2 路口坐标
% 输出：route  1 x N 路口索引序列（闭合，末尾自动回到 route(1)）
%
% 说明：基线应取"最强固定周期路线"才公平，因此统一由本函数生成，
%       避免手写次优序列人为放大主方案优势。

n = size(poi, 1);
D = zeros(n);
for i = 1:n
    for j = 1:n
        D(i, j) = norm(poi(i,:) - poi(j,:));
    end
end

if n <= 8
    % 固定首点为 1，其余全排列按字典序升序枚举 —— 与 Python tsp_route() 的
    % itertools.permutations 顺序完全一致，保证两实现的"最优解并列"时取同一条路线。
    % （此前用 perms(1:n) 全排列 + 逆字典序，导致 corridor6 上取到反向等价环，
    %   指标出现 0.013 s 的伪差异。）
    if n == 1
        P = zeros(1, 0);
    else
        P = flipud(perms(2:n));
    end
    best = inf;
    route = 1:n;
    for r = 1:size(P, 1)
        p = [1, P(r, :)];
        if numel(p) < n
            p = 1;
        end
        d = 0;
        for k = 1:n-1
            d = d + D(p(k), p(k+1));
        end
        d = d + D(p(n), p(1));
        if d < best
            best = d;
            route = p;
        end
    end
else
    route = 1;
    unv = 2:n;
    while ~isempty(unv)
        [~, idx] = min(D(route(end), unv));
        route(end+1) = unv(idx);  %#ok<AGROW>
        unv(idx) = [];
    end
end
end
