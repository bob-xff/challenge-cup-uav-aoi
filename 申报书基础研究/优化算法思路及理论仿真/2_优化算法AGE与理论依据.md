# 优化算法 AGE 与理论依据

> 算法：**AGE 平均新鲜度优先加权多访路线算法**（Age-Weighted Freshness-First routE）
> 实现：`py/age_route.py` ＋ `py/multi_scene.py`（175 组实验入口）
> 目标调整说明：以系统平均新鲜度 `AAoI / W_AAoI` 最低为核心首要目标，峰值阈值合不合规降为次要软约束参考。

---

## 一、要解决的问题

UAV 对 N 个固定路口做无限时长持续巡检。路口 i 的信息年龄定义为

$$A_i(t)=t-L_i(t)$$

其中 $L_i(t)$ 是路口 i 最近一次**成功观测完成**的时刻 [P1][P2]。**核心优化目标（第一优先级）**：直接最小化系统（或路口重要度加权）稳态平均信息年龄 `W_AAoI / AAoI`：

$$\mathrm{W\_AAoI} = \sum_{i=1}^{N} w_i \cdot \mathrm{AAoI}_i,
\qquad \mathrm{AAoI}_i=\frac{1}{T}\cdot\frac{\sum_k g_{i,k}^2}{2}$$

其中 $w_i \propto 1 / A_i^{max}$（归一化，均匀场景退化为 $w_i = 1/N$），$g_{i,k}$ 为路口 $i$ 相邻两次访问间隔。峰值越界 $A_i^{peak} > A_i^{max}$ 降为次要评估参考项（轻量软惩罚 `w_viol = 0.05`），绝不为了强凑单一峰值阈值而牺牲系统整体平均新鲜度。

**决策变量**：周期访问序列 π（先飞哪个路口、再飞哪个路口）、每点访问次数 $n_i$。

**理论前提（为什么不能直接用最短 TSP 闭环）**：

- Liu 等 [P6] 证明 age-optimal 轨迹等价于**以访问间隔为边权的最短哈密顿路径**——即优化对象是间隔结构而非路程本身；
- Wang & Xu [P7] 证明周期巡逻中**「均匀、稀疏地分布访问」优于「单纯最小化路程」**，并给出 AAoI 下界与 2-近似算法；
- Sun 等 [P4] 与 Kadota 等 [P5] 证明 AoI 的非单调性与路径依赖性——刷新更频繁未必更好、贪心策略在不对称网络中容易失效，这正是基线策略（见第四节）的短板来源。

---

## 二、纠偏后的 AGE 算法流程

**核心纠偏**：旧版 `cost = 1e4 * max(0, ratio - 1) + T` 把 `AAoI` 直接丢弃且一合规就停机，导致前 21 组退化成普通 TSP（`EQ`），并在 `real4` 上为硬凑合规反把均龄拉高至 `57.10 s`。新版彻底改为**平均新鲜度主导的多访波束优化（`optimize_age_route`）**：

1. **导出重要度权重**：无显式车流权重时取归一化 $w_i \propto 1 / A_i^{max}$（均匀工况即等权 `1/N`），算出等权 TSP 基准 `W_AAoI_eq`；
2. **新鲜度优先目标函数**：
   $$J(\pi) = \mathrm{W\_AAoI}(\pi) + w_{viol} \cdot \max\Big(0,\ \max_i \frac{g_i}{A_i^{max}} - 1\Big) + 10^{-4}\cdot r \quad (w_{viol}=0.05)$$
3. **波束多访扩展 + 全位点切入精搜**：从 `n=[1,...,1]` 起向外扩展 `1..4` 站多访，结合最长弧二等分插入（`_init_insert`）、`relocate` 精确局部下降与多起点模拟退火（`_anneal`）；
4. **严格零退化防线**：仅当多访方案的主目标 `W_AAoI` 严格不劣于等权 `EQ` 基线时才采纳。在杭州、天津、佛山、走廊等路网上，即使完全等权也能通过“顺路中继点折返重访”直接将锯齿面积降 `4.7%~19.7%`；对近似对称方阵则精准守住最短环下界不做负优化。

---

## 三、参数解释（含依据）

### 3.1 模型参数

| 符号 | 取值 | 含义 | 依据 |
|---|---|---|---|
| $v$ | 15 m/s | UAV 恒速巡航速度 | 工程设定（`uav_config_patrol.m` / `aop_sim.py`） |
| $T_h$ | 2 s | 每站悬停观测时长 | 工程设定 |
| $P(v)$ | Zeng 闭式旋翼模型，P(0)=168.5 W、P(15)=123.0 W | 功耗-速度关系；悬停比巡航贵 37%，是「飞慢反而省电」的物理根源 | **论文 [P9]** |
| $A_i^{max}$ | $=k_i\cdot T_{eq}$ | 路口 i 的峰值新鲜度阈值（服务等级合约，外部给定的绝对秒数） | 指标定义 **[P3]**；$k_i$ 的具体数值为设计参数 |
| $k_i$ | $k_0\cdot\eta^{u_i},\ k_0=1.5$ | 阈值缩放系数；$u_i\in[0,1]$ 是各路口的悬殊度权重 | **设计参数（无论文依据）** |
| η | {1.0, 1.2, 1.4, 1.7, 2.0} | 阈值悬殊程度扫描档位：η=1 全同，越大越悬殊 | 实验设计（本文设定） |
| $n_i$ | $\lceil T/A_i^{max}\rceil$ | 路口 i 一圈被访问的次数，AGE 的核心决策量 | 结构由 **[P6]**（间隔加权）与 **[P7]**（均匀稀疏访问）支撑 |
| $g_{i,k}$ | 由 π 与飞行时间导出 | 路口 i 相邻两次访问的间隔，决定峰值 | **[P3]** 峰值在段末的性质 |
| m | $\sum n_i\ge N$ | 一圈总站数 | **[P7]** 周期路线范式 |

### 3.2 可行性必要条件（本文推导）

$$\sum_i \frac{1}{A_i^{max}}\ \le\ \frac{N}{T_{cycle}}$$

单个 UAV 每 $A_i^{max}$ 秒至少访问 i 一次的直接推论；结构上与实时调度的利用率界 $U=\sum C_i/T_i\le1$ 同构 [P11]（同构参照，非出处）。实测必要不充分：18 个倍率配置中 17 次命中。

### 3.3 去向说明（哪些不引用论文背书）

| 内容 | 性质 |
|---|---|
| $k_0=1.5$、η 档位、$T_h$=2 s、v=15 m/s、仿真时长与 warmup | **工程设定**，经敏感性分析验证稳健，不作为理论断言 |
| $J(\pi)$ 的 10⁴ 罚系数 | 工程设定（保证罚项严格主导周期项） |
| 稳态统计窗口 t>3.5T 后计越界 | 工程设定（排除冷启动暂态） |

---

## 四、对比基线策略（第 4 项仿真中的对照）

| 策略 | 逻辑 | 定位与理论依据 |
|---|---|---|
| **EQ** 等权最短环 | 最短 TSP 闭环，每点一圈一次，恒速 | [P7] 的单访环族；AAoI=T/2（解析 45.0901 s ↔ 仿真 45.091 s） |
| **LAF** 贪心（最久未访问优先） | 每次飞向当前年龄最大的路口 | [P5] 证明其仅在**对称网络＋零切换开销**下最优；本项目路网不对称，前提不成立 |
| **IDX** 索引贪心 | 一步前瞻评分 $(A_i+d_i/v)/A_i^{max}$ | 类 [P5] 的 Whittle Index 思路，但无前瞻整环结构 |
| **MPC** 滚动时域 | 每事件枚举 K=N 长度序列×航速档，选零越界最省电 | 硬约束处理能力 [P10]；线 1 的提案算法，在本文对比中作基线 |

**为什么 LAF/IDX 属于「贪心族」**：二者都只看当前状态/一步得分，无整环规划；AoI 的路径依赖性 [P4] 决定了贪心在阈值悬殊场景必然吃亏——这正是第 4 项对比仿真的核心看点。

---

## 五、参考文献（逐条核实过出处）

- **[P1]** S. K. Kaul, R. D. Yates, M. Gruteser. *Real-time Status: How Often Should One Update?* **IEEE INFOCOM 2012**, pp. 2731–2735. → AoI 概念奠基。
- **[P2]** R. D. Yates, Y. Sun, D. R. Brown III, S. K. Kaul, E. Modiano, S. Ulukus. *Age of Information: An Introduction and Survey.* **IEEE JSAC**, 39(5): 1183–1210, 2021. → AoI 定义与稳态分析综述。
- **[P3]** M. Costa, M. Codreanu, A. Ephremides. *On the Age of Information in Status Update Systems With Packet Management.* **IEEE Trans. Information Theory**, 62(4): 1897–1910, 2016. DOI [10.1109/TIT.2016.2533395](https://doi.org/10.1109/TIT.2016.2533395). → **峰值 AoI 指标的原始出处**。
- **[P4]** Y. Sun, E. Uysal-Biyikoglu, R. D. Yates, C. E. Koksal, N. B. Shroff. *Update or Wait: How to Keep Your Data Fresh.* **IEEE Trans. Information Theory**, 63(11): 7492–7508, 2017. DOI [10.1109/TIT.2017.2735804](https://doi.org/10.1109/TIT.2017.2735804). → AoI 非单调性、路径依赖。
- **[P5]** I. Kadota, A. Sinha, E. Uysal-Biyikoglu, R. Singh, E. Modiano. *Scheduling Policies for Minimizing Age of Information in Broadcast Wireless Networks.* **IEEE/ACM Trans. Networking**, 27(4): 2637–2650, 2019. DOI [10.1109/TNET.2018.2873606](https://doi.org/10.1109/TNET.2018.2873606). → LAF 最优性前提、索引调度。
- **[P6]** J. Liu, X. Wang, B. Bai, H. Dai. *Age-optimal Trajectory Planning for UAV-assisted Data Collection.* **IEEE INFOCOM 2018 Workshops (1st AoI Workshop)**, pp. 553–558. [arXiv:1804.09356](https://arxiv.org/abs/1804.09356). → **年龄最优轨迹 = 间隔加权最短哈密顿路径**（AGE 的直接理论骨架）。
- **[P7]** W. Wang, J. Xu. *Approximation Schemes for Age of Information Minimization in UAV Grid Patrols.* **Ad Hoc Networks**, 166: 103686, 2025. DOI [10.1016/j.adhoc.2024.103686](https://doi.org/10.1016/j.adhoc.2024.103686), [arXiv:2412.14273](https://arxiv.org/abs/2412.14273). → **周期路线、AAoI 下界、2-近似、均匀稀疏访问优于最短路程**（本项目最直接的算法依据）。
- **[P8]** 高思华等. 信息年龄约束下的无人机数据采集能耗优化路径规划算法. **电子与信息学报**, 2024, 46(10): 4024–4034. DOI [10.11999/JEIT240075](https://doi.org/10.11999/JEIT240075). → AoI 硬约束＋能耗最小化的中文同类范式。
- **[P9]** Y. Zeng, J. Xu, R. Zhang. *Energy Minimization for Wireless Communication With Rotary-Wing UAV.* **IEEE Trans. Wireless Communications**, 18(4): 2329–2345, 2019. DOI [10.1109/TWC.2019.2902559](https://doi.org/10.1109/TWC.2019.2902559). → 旋翼功耗闭式模型 P(v)。
- **[P10]** D. Q. Mayne, J. B. Rawlings, C. V. Rao, P. O. Scokaert. *Constrained Model Predictive Control: Stability and Optimality.* **Automatica**, 36(6): 789–814, 2000. DOI [10.1016/S0005-1098(99)00214-9](https://doi.org/10.1016/S0005-1098(99)00214-9). → MPC 基线方法论。
- **[P11]** C. L. Liu, J. W. Layland. *Scheduling Algorithms for Multiprogramming in a Hard-Real-Time Environment.* **JACM**, 20(1): 46–61, 1973. DOI [10.1145/321738.321743](https://doi.org/10.1145/321738.321743). → 利用率型判据同构参照。
- **[P12]** R. D. Yates, S. K. Kaul. *The Age of Information: Real-Time Status Updating by Multiple Sources.* **IEEE Trans. Information Theory**, 65(3): 1807–1827, 2019. → 多源更新。
