# 环境接口、奖励与终止条件

实现位于 `environment/sumo_env.py`。`IntersectionEnv` 遵循 Gymnasium 接口，1 步 = 1 s 仿真时间。

## 创建与重置

```python
from environment.sumo_env import IntersectionEnv
env = IntersectionEnv(traffic_density="medium", ego_route="left", max_steps=300)
obs, info = env.reset(seed=3000, options={"density": "high", "ego_route": "right", "initial_signal_phase": 2})
obs, reward, terminated, truncated, info = env.step(action)   # action ∈ {0..14}
```

`reset(seed=...)` 同时决定背景交通随机种子、信号初始相位（0–89 s）、主车起点（北进口道 20–80 m 均匀）和起始车道（0/1），因此同一种子的场景完全可复现。`options` 可指定 `density`、`ego_route`、`initial_signal_phase`。

## 动作（15 个）

`action = 5 * lane_request + acc_index`。`lane_request`：0 保持、1 向左换道、2 向右换道；`acc_index` 0–4 对应加速度 −3、−1、0、+1、+2 m/s²。`info["action_mask"]`（长度 15 的布尔数组）标出合法动作，换道动作在以下任一情况下被屏蔽：

- 相邻车道不存在；
- 主车不在北进口道，或距停止线不足 30 m；
- 相邻车道前后间距不安全；
- 上次换道完成后 3 步内（冷却）。

主车关闭 SUMO 自主换道（`setLaneChangeMode(512)`），换道只由动作触发；纵向运动受 SUMO 跟驰与安全规则约束。

## 观测（16 维，已归一化）

| 维度 | 含义 |
|---:|---|
| 0 | 主车速度 / 13.89 |
| 1 | 距停止线距离 / 250 |
| 2 | 信号：红 0、黄 0.5、绿或无 1 |
| 3, 4 | 前车间距、前车速度（无前车取默认值） |
| 5 | 相对速度，范围 [−1, 1] |
| 6 | 是否存在前车 |
| 7–9 | 目标出口独热：直行、左转、右转 |
| 10 | 北进口道是否位于车道 1 |
| 11, 12 | 向左、向右换道是否合法（来自动作掩码，含冷却） |
| 13 | 需要换道方向：向左 1、向右 −1、无需换道 0 |
| 14 | 距 30 m 换道截止点的余量（归一化） |
| 15 | 当前信号相位剩余时间 / 42 s |

目标车道：左转为车道 1，右转为车道 0，直行两条车道均可。

## 奖励

每步奖励为各项之和：

| 项 | 数值 |
|---|---|
| 通行进度 | 2.0 × 归一化前进量 |
| 时间 | −0.05 / 步 |
| 加速度、加加速度 | −0.03 (a/3)²，−0.02 (jerk/5)² |
| 跟车间距 | 间距小于 max(5, 2 + 1.5v) 时惩罚 |
| TTC | TTC < 3 s 且在接近前车时惩罚 |
| 换道请求 | 合法 −0.05，非法 −0.3 |
| 车道势函数塑形 | γΦ(s′) − Φ(s)，位于目标车道时 Φ = 3，终止状态 Φ = 0，γ = 0.99 |
| 无理由停车 | −0.2 / 步（速度 < 0.5 m/s、未请求加速、前方 10 m 内无车、且不是在停止线 15 m 内等红黄灯） |
| 通过路口 | +30 |
| 错过换道 | −50 |
| 超时（300 步） | −30 |
| 碰撞 / 闯红灯 | −100 / −100 |
| 传送 / 主车异常消失 | −50 / −100 |

势函数塑形保证"换过去再换回来"的净收益不为正，`--gamma` 必须保持 0.99。

## 终止与结局

回合在以下情形结束，评估记录的 `outcome` 取其一（优先级自上而下）：

| outcome | 条件 |
|---|---|
| `collision` | 发生碰撞 |
| `red_violation` | 确认闯红灯 |
| `teleported` | 被 SUMO 传送 |
| `passed` | 进入指定出口道路，且无上述事件 |
| `missed_lane` | 距停止线 < 30 m 仍在错误车道，回合终止 |
| `timeout` | 达到 300 步仍未通过 |

`info` 中另含 `lane_change_requested/allowed/completed`、`remaining_distance_m`、`reward_*` 分项等字段，评估脚本据此生成逐回合记录。
