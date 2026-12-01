# 仿真环境接口与奖励函数

## 1. 环境概述

项目使用 SUMO 和 TraCI 构建信号交叉口车辆通行仿真环境，并封装为 Gymnasium 接口。环境核心类 `IntersectionEnv` 负责初始化 SUMO 仿真进程、加载路网和交通流、控制主车及其他交通参与者、获取主车状态与交通信号及前车信息、执行纵向加速度控制、计算每步奖励，以及判断碰撞、闯红灯、成功通行和超时等事件。

基本交互形式为：

```python
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(action)
```

## 2. 主车路线

主车从北侧进口道进入交叉口，按回合开始前指定的路线通行。

| 路线 | 进口道 | 出口方向 |
|---|---|---|
| straight | `n_s` | `south_out` |
| left | `n_e` | `east_out` |
| right | `n_w` | `west_out` |

路线通过环境参数或 `reset()` 的 `options` 指定，是预先给定的实验条件，而非策略在线选择的动作。

## 3. 动作空间

环境采用离散动作空间：

```python
gymnasium.spaces.Discrete(5)
```

| 动作编号 | 目标加速度（m/s²） | 控制含义 |
|---:|---:|---|
| 0 | -3 | 强减速 |
| 1 | -1 | 减速 |
| 2 | 0 | 保持 |
| 3 | +1 | 加速 |
| 4 | +2 | 较强加速 |

动作主要控制主车纵向运动，实际加速度和车速还受 SUMO 车辆模型、速度上限及其他仿真约束影响。

## 4. 状态空间

环境采用 7 维连续状态空间：

```python
gymnasium.spaces.Box(
    low=[0, 0, 0, 0, 0, -1, 0],
    high=[1, 1, 1, 1, 1, 1, 1]
)
```

状态向量为：

$
s_t =
[v_t,d_t,l_t,g_t,v_{lead,t},\Delta v_t,p_t]
$

| 索引 | 变量 | 含义 | 归一化或编码 |
|---:|---|---|---|
| 0 | Speed | 主车速度 | 除以 13.89 m/s |
| 1 | Remaining Distance | 主车到交叉口的剩余距离 | 除以 250 m |
| 2 | Traffic Signal | 交通信号状态 | Red=0，Yellow=0.5，Green/无即将到达信号=1 |
| 3 | Leader Gap | 与前车的距离 | 除以 100 m |
| 4 | Leader Speed | 前车速度 | 除以 13.89 m/s |
| 5 | Relative Speed | 主车速度减前车速度 | 除以 13.89 并裁剪到 [-1,1] |
| 6 | Leader Present | 是否存在前车 | 0 或 1 |

状态值经归一化和裁剪后落在上述 Box 范围内；相对速度允许负值，因此下界为 -1。

当主车前方不存在有效前车时，`Leader Present = 0`，前车距离取无前车默认值，前车速度和相对速度取 0。因此，判断是否存在前车不能只看前车距离或速度，应同时使用第 6 维 `Leader Present`。

当前状态空间不含显式路线编码，不同路线作为实验场景条件，通过环境配置和评估分组区分。

### 4.1 可选的目标条件换道任务

使用 `IntersectionEnv(lane_change_control=True, randomize_ego_spawn=True)` 时，原 7 维状态后增加 6 维：`[目标直行, 目标左转, 目标右转, 当前是否在左车道, 左侧换道是否可请求, 右侧换道是否可请求]`。目标由回合开始前的 `ego_route` 决定，路线仍由 SUMO 固定；策略只选择纵向加速度和换道请求。新动作空间为 `Discrete(15)`：动作 `a % 5` 是原五档加速度，`a // 5` 为 0（不换道）、1（向左）、2（向右）。旧模式维持 7 维、5 动作接口。

随机起点从北侧进口道的 20–80 m 范围采样；启用换道任务时，起始车道也从两条入口车道采样。目标出口仍为直行 `south_out`、左转 `east_out`、右转 `west_out`。相邻车道安全标志依据当前车道前后车辆间距，靠近停止线 30 m 以内不接受换道请求；即使标志为可请求，SUMO 仍可拒绝不安全的实际换道。非法或不安全请求会被忽略并计入小额惩罚。`info` 会记录换道是否请求、是否被初筛允许及是否实际完成。

该任务仍以进入指定出口道路作为“通过路口”，未加入在线路线规划或横向转向控制。由于状态与动作维度变化，旧模型检查点与新任务不兼容，需要重新训练；新模式的模型、训练和评估结果分目录保存。

## 5. 交通密度

| 密度 | 缩放系数 | 说明 |
|---|---:|---|
| low | 0.5 | 低交通需求 |
| medium | 1.0 | 基准交通需求 |
| high | 1.5 | 高交通需求 |
| extreme | 2.0 | 极端压力测试 |

Extreme 主要用于评估策略在更高交通压力下的表现，尚不能视为与常规密度具有相同标定依据的标准场景。

## 6. 随机种子

环境支持通过 Gymnasium 的 `reset(seed=...)` 和实验配置设置随机种子。训练阶段用训练随机种子控制场景生成和实验过程，训练 episode 的环境种子为：

$
seed_{env}=100000+seed_{train}\times10000+episode
$

评估阶段使用独立测试种子（默认从 1000 开始），不同算法使用相同测试种子，以尽可能保证评估场景一致。

## 7. 奖励函数

### 7.1 总奖励

每个仿真步的奖励由七部分组成，用于鼓励车辆向目标方向行驶，限制过大的加速度、加加速度和不安全跟车行为，并评价最终通行结果：

$
R_t =
R_{progress}
+R_{time}
+R_{acceleration}
+R_{jerk}
+R_{gap}
+R_{ttc}
+R_{terminal}
$

### 7.2 通行进度奖励

鼓励主车向前行驶。主车存在于仿真环境中时，按本步实际行驶进度计算：

$
R_{progress}=
2.0\frac{progress}{v_{max}\Delta t}
$

其中 \(progress\) 为当前仿真步的实际行驶进度，\(v_{max}=13.89\) m/s，\(\Delta t=1.0\) s。

### 7.3 时间惩罚

每步固定惩罚，抑制不必要的等待和低效通行：

$
R_{time}=-0.05
$

### 7.4 加速度惩罚

降低过大的纵向加速度。主车存在时，按当前实际加速度 \(a_t\) 计算：

$
R_{acceleration}=
-0.03\left(\frac{|a_t|}{3.0}\right)^2
$

### 7.5 加加速度惩罚

降低相邻控制步之间过于剧烈的加速度变化：

$
jerk_t=\frac{a_t-a_{t-1}}{\Delta t}
$

$
R_{jerk}=
-0.02\left(\frac{|jerk_t|}{5.0}\right)^2
$

### 7.6 安全距离惩罚

存在前车时，计算动态安全距离，其中 \(v_t\) 为主车当前速度：

$
d_{safe}=\max(5.0,\ 2.0+1.5v_t)
$

当主车与前车的实际距离 \(gap_t<d_{safe}\) 时触发惩罚：

$
risk_{gap}=\frac{d_{safe}-gap_t}{d_{safe}}
$

$
R_{gap}=-0.5(risk_{gap})^2
$

实际距离不小于安全距离或不存在前车时，该项为 0。

### 7.7 TTC 惩罚

存在前车时，定义闭合速度：

$
v_{closing}=v_{ego}-v_{leader}
$

仅当 \(v_{closing}>0.1\) m/s 时计算碰撞时间 TTC：

$
TTC=\frac{gap}{v_{closing}}
$

当 \(TTC<3.0\) s 时触发惩罚：

$
risk_{ttc}=\frac{3.0-TTC}{3.0}
$

$
R_{ttc}=-0.5(risk_{ttc})^2
$

闭合速度不大于 0.1 m/s 或 TTC 不小于 3 秒时，该项为 0。

### 7.8 终止奖励

终止奖励根据回合结束事件计算，用于区分成功通行与失败事件。

| 终止事件 | 奖励变化 |
|---|---:|
| 碰撞 | -100 |
| 闯红灯 | -100 |
| Teleport | -50 |
| 成功通过交叉口且未闯红灯 | +30 |
| 主车异常消失且未到达目标 | -100 |

这些条件在代码中独立判断，某些情况下可能叠加。

### 7.9 回合总奖励的解释

由于各奖励项累加，回合总奖励可能受累计进度奖励影响，即使发生失败事件，也不能仅凭总奖励大小判断该回合是否安全。实验分析需结合碰撞、闯红灯、Teleport、超时和安全通行率等独立指标。

## 8. 回合终止条件

环境用 `terminated` 和 `truncated` 区分任务终止与时间截断：

- **Terminated**：主车成功通过交叉口、发生碰撞、违反红灯通行规则、被 SUMO 移除或 Teleport、异常消失且未到达目标，这些事件可能使任务提前终止。
- **Truncated**：仿真步数达到上限时回合被截断，默认 \(MAX\_STEPS=300\)。

评估统计中，超时应与成功通行、碰撞等任务终止事件分别记录。

## 9. 环境使用示例

```python
from environment.sumo_env import IntersectionEnv

env = IntersectionEnv(
    density="medium",
    gui=False,
    max_steps=300
)

obs, info = env.reset(seed=42, options={"route": "straight"})

done = False
total_reward = 0.0

while not done:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    done = terminated or truncated

print("Total reward:", total_reward)
env.close()
```

示例使用随机动作，仅用于检查环境接口能否正常工作，不代表有效控制策略。

## 10. 评价指标与环境边界

环境和评估程序记录回合奖励、成功通行、碰撞、闯红灯、超时、Teleport、通行时间、平均速度、停车步数、急减速步数和最小前车距离等指标。

需要注意：

1. 最小前车距离是诊断指标，不是独立的碰撞判定标准。
2. TTC 依赖当前前车和闭合速度，不能覆盖所有潜在冲突情形。
3. 信号状态与交叉口边界的判断依赖 SUMO 网络和 TraCI 信息。
4. 当前环境只研究纵向控制，不代表完整自动驾驶系统。
5. 仿真中的安全表现不能直接推广为真实道路安全结论。
