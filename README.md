# 基于深度强化学习的自动驾驶车辆交叉口通行决策研究

## 1. 项目简介

本课程项目基于 SUMO（Simulation of Urban MObility）构建四岔信号交叉口通行决策环境，研究规则控制、表格型 Q-learning、DQN 和 Double DQN 在信号交叉口中的车辆加减速与换道决策能力。自动驾驶车辆作为主车（Ego Vehicle），以车速、距停止线距离、信号状态、前车信息、目标出口和车道信息为状态，以纵向加速度和换道请求为联合动作，在不同交通密度、通行方向和动态交通流条件下完成通行任务。

项目重点关注通行效率、交通安全性和驾驶行为稳定性。各方法共用同一环境接口、状态、动作和奖励函数，通过多随机种子训练、跨密度评估、分路线测试和训练/验证/测试种子分离进行比较。

在前期实验中，学习方法的主要失败是"超时"：主车停在错误车道或远离停止线的位置，直到回合结束。针对这一问题，当前版本引入动作屏蔽、车道势函数塑形、错过换道终止、验证选模等设计（见 3.5 节），本文档描述的是该版本的完整实现、复现方法和实验结果。

## 2. 研究目标

1. 不同强化学习算法能否在信号交叉口环境中学习有效的通行策略？
2. 强化学习相较于规则控制，能否取得相当的通行率和通行效率？
3. 车道约束（需在停止线前换到目标车道）是否是学习方法的主要难点，哪些设计能缓解？
4. 交通密度和目标出口对各方法表现的影响如何？
5. 在保证安全的前提下，车辆能否实现较高的通行效率和较平稳的驾驶行为？

## 3. 仿真环境与任务定义

### 3.1 交叉口环境

四岔信号交叉口，信号周期 90 s（相位 42/3/42/3 s），北进口道为双车道。主车在北进口道 20–80 m 范围内随机位置、随机车道生成，按预先指定的出口直行、左转或右转；目标出口在回合开始前给定，策略不在线选择路线。

| 路线 | 进口道 | 出口方向 | 目标车道 |
|---|---|---|---|
| Straight | `n_s` | `south_out` | 任一车道 |
| Left | `n_e` | `east_out` | 车道 1 |
| Right | `n_w` | `west_out` | 车道 0 |

其他车辆由 SUMO 按设定的交通需求发车并随机选择路线，场景由种子控制，可复现。主车关闭 SUMO 自主换道，换道只由动作触发，纵向运动和换道仍受 SUMO 的安全规则约束。

### 3.2 交通密度

| 密度 | 交通流缩放系数 | 说明 |
|---|---:|---|
| Low | 0.5 | 低交通需求 |
| Medium | 1.0 | 基准交通需求 |
| High | 1.5 | 高交通需求 |
| Extreme | 2.0 | 极端压力测试，不属于已标定的常规场景 |

Low、Medium、High 用于常规训练与评估。标定方法与结果见 [docs/calibration.md](docs/calibration.md)。

### 3.3 动作空间

15 个联合动作：`动作编号 = 5 × 换道请求 + 加速度档位`，换道请求 0 保持、1 向左、2 向右。

| 加速度档位 | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| 加速度（m/s²） | −3 | −1 | 0 | +1 | +2 |

动作 0–4 保持车道，5–9 请求向左换道，10–14 请求向右换道。环境返回长度 15 的合法动作掩码 `info["action_mask"]`，换道动作在相邻车道不存在、距停止线不足 30 m、相邻车道间距不安全、换道后 3 步内时被屏蔽。

### 3.4 状态空间

16 维、已归一化的状态向量：

| 维度 | 状态变量 | 含义 |
|---:|---|---|
| 0 | Speed | 主车速度 |
| 1 | Remaining Distance | 距停止线距离 |
| 2 | Traffic Signal | 红 0、黄 0.5、绿或无即将到达的信号 1 |
| 3–4 | Leader Gap / Speed | 前车间距、前车速度 |
| 5 | Relative Speed | 与前车相对速度 |
| 6 | Leader Present | 是否存在前车 |
| 7–9 | Goal Exit | 直行、左转、右转独热编码 |
| 10 | Lane | 北进口道是否位于车道 1 |
| 11–12 | Lane Available | 向左、向右换道当前是否合法（含冷却） |
| 13 | Lane Need | 需要换道方向：向左 1、向右 −1、无需 0 |
| 14 | Lane Slack | 距 30 m 换道截止点的余量 |
| 15 | Phase Remaining | 当前信号相位剩余时间 |

无前车时前车距离和速度取约定默认值，并由 `Leader Present` 区分。

### 3.5 针对超时失败的任务设计

| 设计 | 内容 |
|---|---|
| 动作屏蔽 | 训练探索、贪心决策和目标 Q 值计算都使用掩码，非法换道不会被选中或抬高目标值 |
| 车道势函数塑形 | 位于目标车道时 Φ = 3，奖励项 γΦ(s′) − Φ(s)（γ = 0.99），往返换道净收益不为正 |
| 错过换道终止 | 距停止线 < 30 m 仍在错误车道：回合终止，−50，结局记为 `missed_lane` |
| 无理由停车惩罚 | 低速、未请求加速、前方 10 m 内无车、且不是在停止线 15 m 内等红黄灯：−0.2 / 步 |
| 超时惩罚 | 300 步未通过：−30 |
| 场景采样 | 训练时直行 / 左转 / 右转权重 0.2 / 0.4 / 0.4 |
| 验证选模 | 每 50 回合在独立验证种子（2000 起）上贪心评估，保存通行率（并列时平均奖励）最高的模型 |

通过的定义是进入指定出口道路，且无碰撞、闯红灯或传送，不代表驶完整条出口道路。

## 4. 控制方法

| 方法 | 说明 |
|---|---|
| Rule-based | 依据信号、速度和前车距离的规则控制，并在需要时提前换到目标车道，无需训练，作为传统控制基准 |
| Q-learning | 12 维离散状态 × 15 动作的 Q 表；学习率 0.1，γ = 0.99，ε 由 1.0 衰减到 0.05（70% 训练回合时到底） |
| DQN | MLP 64-64 近似 Q 函数，经验回放（20 000）、批大小 64、学习率 1e-3、目标网络每 200 次梯度更新硬更新 |
| Double DQN | 在 DQN 基础上将动作选择与目标值评价分离，缓解 Q 值过估计 |

## 5. 奖励函数

每步总奖励为各项之和：

$$
R_t = R_{\text{progress}} + R_{\text{time}} + R_{\text{acc}} + R_{\text{jerk}} + R_{\text{gap}} + R_{\text{ttc}} + R_{\text{lane}} + R_{\text{stall}} + R_{\text{terminal}}
$$

| 奖励项 | 计算方式 | 作用 |
|---|---|---|
| 通行进度 | $2.0 \times \frac{\text{progress}}{v_{\max}\Delta t}$ | 鼓励前进 |
| 时间惩罚 | $-0.05$ / 步 | 减少等待 |
| 加速度 / 加加速度 | $-0.03(a/3)^2$，$-0.02(\text{jerk}/5)^2$ | 改善平顺性 |
| 安全距离 | 存在前车且间距小于 $\max(5.0,\ 2.0+1.5v)$ 时惩罚 | 减少过近跟车 |
| TTC | 接近前车且 TTC < 3 s 时惩罚 | 降低追尾风险 |
| 换道 | 请求合法 −0.05、非法 −0.3，加势函数塑形项 | 约束换道行为并引导到目标车道 |
| 无理由停车 | −0.2 / 步（条件见 3.5） | 抑制停滞 |
| 终止奖励 | 见下表 | 鼓励安全完成任务 |

| 终止事件 | 奖励 |
|---|---:|
| 成功通过交叉口 | +30 |
| 错过换道 | −50 |
| 超时（300 步） | −30 |
| 碰撞 / 闯红灯 | −100 / −100 |
| 传送（被仿真移除） | −50 |
| 主车异常消失且未到达 | −100 |

终止惩罚按各自条件独立计算。总回合奖励不能简单解释为通行时间的线性函数，也不应仅凭它判断策略安全性。观测、动作掩码和终止条件的更多细节见 [docs/environment.md](docs/environment.md)。

## 6. 项目结构

```text
Cross-DRL/
├── algorithms/      Q-learning、DQN、Double DQN、状态离散化、回放池、网络
├── baseline/        规则控制器
├── environment/     SUMO 环境 sumo_env.py 与路网源文件、配置（network/）
├── training/        train_q_learning.py、train_dqn.py（train_double_dqn.py 为简写入口）
├── evaluation/      统一评估协议 common.py、各算法评估入口、交通流标定 calibrate.py
├── visualization/   plot_results.py（图表与汇总 CSV）、record_demo.py（演示视频）
├── tests/           自动化测试
├── models/q_learning/seed_<S>/     Q 表（.npz 数据 + .json 元数据，两者都需要）
├── results/<算法>/seed_<S>/         训练日志、验证日志、检查点、评估结果；results/rule_based/ 为基线
├── results/figures/                图表与汇总 CSV
├── demo_videos/     演示视频
├── docs/            环境说明、交通流标定、SUMO 配置
├── main.py          规则控制器演示
├── run.py           交通流统计（无主车控制）
├── build_network.py 由 XML 源文件重建路网
└── run_all.sh       完整复现流程（训练 → 评估 → 绘图）
```

## 7. 环境配置

Python 3.10、SUMO 1.28.0，依赖见 `requirements.txt`（视频录制依赖在文件末尾，仅录制时需要）。SUMO 安装与 `SUMO_HOME` 设置见 [docs/sumo_setup.md](docs/sumo_setup.md)。

```bash
pip install -r requirements.txt
```

## 8. 快速运行

### 8.1 环境演示

规则控制器演示，不代表强化学习模型的成绩：

```bash
python main.py --gui --density medium --route straight
python main.py --gui --density low --route all --start-red
```

`--route` 可取 `straight`、`left`、`right`、`all`（依次重开三个回合）；`--start-red` 将初始信号设为南北红灯以复现等待场景；`--density` 可取 `low`、`medium`、`high`、`extreme`。终端显示信号变化、红灯等待步数、起点位置、起始车道、目标出口和是否通过。

### 8.2 交通流统计

不含主车控制的背景交通仿真，输出逐秒排队数据到 `results/csv/queues.csv`：

```bash
python run.py --gui --steps 1000 --seed 42
```

### 8.3 网络构建

仓库已包含可用的路网文件。修改 `environment/network/` 下的节点、边或路线源文件后，重新生成：

```bash
python build_network.py
```

### 8.4 交通流标定

```bash
python -m evaluation.calibrate --seeds 10 --routes straight left right
```

## 9. 模型训练

三个训练种子（42、43、44），每个模型 800 回合，密度混合采样（Low/Medium/High），目标出口按 0.2/0.4/0.4 采样，共 9 个独立训练模型、7200 个训练回合。

```bash
python -m training.train_q_learning --seeds 42 43 44 --episodes 800
python -m training.train_dqn --algorithm dqn --seeds 42 43 44 --episodes 800
python -m training.train_dqn --algorithm double_dqn --seeds 42 43 44 --episodes 800
```

输出：`results/<算法>/seed_<S>/training_log.csv`、`validation_log.csv`；DQN 类含 `checkpoint.pt`（最后一回合）和 `best_checkpoint.pt`（验证最优）；Q-learning 的 `q_table.npz` 与 `best_val_q_table.npz` 位于 `models/q_learning/seed_<S>/`。同名种子会被覆盖，重跑前请备份。可调参数见 `python -m training.train_dqn --help`（学习率、批大小、探索衰减、验证间隔等）。

训练回合种子为 `100000 + 训练种子 × 10000 + 回合号`，验证种子 2000 起，测试种子 3000 起，三者互不重叠。800 回合是本轮比较设置，不能说明模型已经收敛。

## 10. 模型评估

评估关闭探索，默认读取验证最优模型（`--final-model` 改用最后一回合）。

| 参数 | 设置 |
|---|---|
| 测试种子 | 3000–3019（回合 *i* 使用 3000 + *i*，所有方法共用） |
| 密度 × 出口 | Low/Medium/High × Straight/Left/Right，每组合 20 回合 |
| 每个模型 | 180 回合；每种学习算法 540 回合（3 个训练种子）；规则基线 180 回合；共 1800 回合 |

```bash
python -m evaluation.evaluate_q_learning --all-seeds --episodes 20 --seed 3000
python -m evaluation.evaluate_dqn --algorithm dqn --all-seeds --episodes 20 --seed 3000
python -m evaluation.evaluate_dqn --algorithm double_dqn --all-seeds --episodes 20 --seed 3000
python -m evaluation.evaluate_rule_based --episodes 20 --seed 3000
```

结果写入 `evaluation_episodes.csv`（逐回合）和 `evaluation_summary.csv`（按密度和出口汇总，含 Wilson 95% 区间）；新结果与文件中其他（密度，出口）行合并，`--overwrite` 整体替换。重新训练某个模型后，请对该算法加 `--overwrite` 重新评估；旧记录与新记录混在同一文件里时，`visualization.plot_results` 会报错提示。`--density` 可选 `low/medium/high/all/all+extreme`，`--route` 可选 `straight/left/right/all`。同一测试场景在不同训练种子间重复使用，540 次评估不是 540 个独立场景。Q-learning 贪心决策遇到并列最大值时用随机数打破平局，因此逐回合结果与评估顺序有关；按上述命令的完整顺序运行可得到与 `results/` 相同的结果。

## 11. 评价指标

| 类别 | 指标 |
|---|---|
| 通行效率 | 回合奖励、成功回合通行时间、平均速度、停车步数 |
| 安全与失败 | 安全通行率、碰撞率、闯红灯率、超时率、传送率、错过换道率、超时发生位置（距停止线 30 m 内/外）、最小跟车距离 |
| 换道行为 | 换道请求、实际完成和初筛拒绝次数 |
| 平顺性 | 急减速步数（加速度 ≤ −3 m/s²） |

通行时间仅统计成功回合，需结合通行率解释；换道次数并非越多越好。

## 12. 实验结果与分析

测试种子 3000–3019，3 个训练种子，共 1800 个评估回合。重新生成图表和汇总 CSV（不重新运行仿真）：

```bash
python -m visualization.plot_results
```

### 12.1 总体结果

| 方法 | 测试次数 | 安全通过 | 通行率（95% CI） | 超时 | 错过换道 | 碰撞/闯红灯/传送 |
|---|---:|---:|---|---:|---:|---:|
| Rule-based | 180 | 180 | 100%（97.9–100） | 0 | 0 | 0 |
| Q-learning | 540 | 493 | 91.3%（88.6–93.4） | 0 | 47 | 0 |
| DQN | 540 | 535 | 99.1%（97.9–99.6） | 0 | 5 | 0 |
| Double DQN | 540 | 531 | 98.3%（96.9–99.1） | 0 | 9 | 0 |

| 方法 | 三个训练种子通行率（42 / 43 / 44） | 均值 ± 标准差 |
|---|---|---:|
| Q-learning | 93.9% / 91.1% / 88.9% | 91.3% ± 2.5% |
| DQN | 97.2% / 100% / 100% | 99.1% ± 1.6% |
| Double DQN | 100% / 95.0% / 100% | 98.3% ± 2.9% |

全部 61 次失败均为 `missed_lane`，没有超时、碰撞、闯红灯或传送。错过换道会立即终止回合，因此超时为 0 部分由结局定义造成，应与 `missed_lane` 一起看。以上是描述性比较，3 个训练种子不足以判断 DQN 与 Double DQN 的优劣。

### 12.2 训练曲线

![训练曲线](results/figures/training_curves.png)

三种算法的训练奖励（50 回合滑动平均）都从约 11–17 上升到 38–47，通行比例从约 0.6 升到 0.8–0.95，说明学习有效。Double DQN 和 DQN 在后期高于 Q-learning（最后 100 回合通行比例：Q-learning 0.78–0.88，DQN 0.89–0.93，Double DQN 0.91–0.96）。曲线到 800 回合仍有波动，未见明确的收敛平台。训练通行比例含 ε 探索，应与关闭探索的测试结果分开解读。

![训练中的失败类型](results/figures/training_failures.png)

训练中几乎没有超时和碰撞，失败几乎全是错过换道，且每 100 回合的次数随训练从约 40 降到 4–11（Q-learning 仍有 12–22），说明动作屏蔽、势函数塑形和终止惩罚抑制了停滞类失败，剩余难点是及时换到目标车道。

### 12.3 验证曲线

![验证曲线](results/figures/validation_curves.png)

DQN 在多个检查点的验证通行率达到 1.0，但并不稳定：种子 44 在第 750 回合为 1.0，第 800 回合却降到 0.69，因此按验证结果选最佳检查点而不是直接取最后一个模型是必要的。Double DQN 三个种子在约 600 回合后基本稳定在 1.0，只有种子 42 在第 750、800 回合回落到 0.96。Q-learning 最高只有 0.93，种子 43、44 在末期还有回落。九个模型均每 50 回合验证一次，共 16 个验证点。

### 12.4 测试比较

![测试比较](results/figures/test_comparison.png)

Q-learning 的通行率最低（91.3%），成功回合的平均通行时间最长（43.0 s，DQN 32.3 s、Double DQN 32.3 s），每回合换道次数也最多（1.78 次，DQN 0.77，Double DQN 1.04），说明表格方法的决策更犹豫、换道更不精准。DQN 与 Double DQN 的通行时间不高于规则基线，但通行时间只统计成功回合，且规则基线 100% 通行，不能据此说学习方法更优。

### 12.5 失败构成

![失败构成](results/figures/failure_breakdown.png)

失败全部集中在左转（31）和右转（30），直行为 0：直行两条车道都可通过，不需要换道，失败的唯一来源是没有及时换道。失败具有模型特异性：DQN 的 5 次来自训练种子 42，只在右转（起始在 1 号车道，约 160–172 m 处起未发起换道）；Double DQN 的 9 次来自训练种子 43，只在左转（起始已在正确车道，却做了一次错误换道）；Q-learning 三个种子都有失败，左转 22、右转 25。这些失败只对应少数几个测试种子在不同交通密度下重复出现（DQN 为种子 3007、3019，Double DQN 为 3004、3008、3016，同一测试种子的主车起点相同），因此失败数不宜当作独立样本。这表明剩余失败更像单个模型的策略缺陷，而不是某种算法的系统性问题，也说明评估必须使用多个训练种子。

### 12.6 分场景比较

![分场景比较](results/figures/scenario_comparison.png)

直行在所有方法和密度下均为 100%。Q-learning 的失败在三种密度下分布接近（Low 17、Medium 14、High 16 次），没有明显随密度上升的趋势，说明失败主要来自换道决策本身，而不是交通拥挤。每个格子只有 60 个回合（3 个训练种子 × 20），相差一两个回合就会改变百分比，不宜过度解读单个格子。

汇总 CSV：`results/figures/comparison.csv`、`per_training_seed.csv`、`per_scenario.csv`、`failures.csv`。


## 13. 视频演示

`demo_videos/` 中为三种算法在三个出口的演示：Q-learning（训练种子 42）、DQN（训练种子 43）、Double DQN（训练种子 44），中等交通密度。每段 20 秒、100 帧、5 fps，对应 100 秒连续仿真（5 倍速）。主车通过指定出口后由 SUMO 接管并继续展示交通，不表示强化学习控制了完整 100 秒。视频是从测试种子 3000 起、第一个成功通过的回合，是成功案例而不是完整测试集的表现。

| 算法 | 直行 | 左转 | 右转 |
|---|---|---|---|
| Q-learning | [视频](demo_videos/q_learning_seed42_medium_straight_test3000.mp4)（55 s 通过） | [视频](demo_videos/q_learning_seed42_medium_left_test3000.mp4)（70 s） | [视频](demo_videos/q_learning_seed42_medium_right_test3001.mp4)（24 s，种子 3001） |
| DQN | [视频](demo_videos/dqn_seed43_medium_straight_test3000.mp4)（55 s） | [视频](demo_videos/dqn_seed43_medium_left_test3000.mp4)（69 s） | [视频](demo_videos/dqn_seed43_medium_right_test3000.mp4)（54 s） |
| Double DQN | [视频](demo_videos/double_dqn_seed44_medium_straight_test3000.mp4)（56 s） | [视频](demo_videos/double_dqn_seed44_medium_left_test3000.mp4)（69 s） | [视频](demo_videos/double_dqn_seed44_medium_right_test3000.mp4)（54 s） |

模型或环境改变后需要重新录制。录制脚本需要 SUMO-GUI 和图形环境（无显示器的服务器用 `xvfb-run` 包一层），额外依赖 `imageio imageio-ffmpeg pillow`：

```bash
python -m visualization.record_demo                                           # Q-learning，种子 42，三个出口
python -m visualization.record_demo --algorithm dqn --train-seed 43
python -m visualization.record_demo --algorithm double_dqn --train-seed 44 --route left --density high
xvfb-run -a -s "-screen 0 1400x900x24" python -m visualization.record_demo    # 无显示器时
```

默认先无界面试跑并选用第一个成功通过的测试种子；`--no-require-pass` 固定使用 `--seed`，可用来录制失败案例。输出 `demo_videos/<算法>_seed<训练种子>_<密度>_<出口>_test<测试种子>.mp4` 和一个 metadata JSON。`--final-model` 使用最后一回合模型；`--font` 指定水印字体。

## 14. 自动化测试

```bash
python -m unittest discover -s tests -v
```

共 24 项测试，覆盖三条路线、随机场景复现、种子生命周期、换道执行与拒绝、动作掩码、势函数塑形、换道冷却、错过换道终止、停滞与超时惩罚、红灯停止线、Q-learning 掩码处理，以及结果合并、种子发现、训练采样等辅助功能。GitHub Actions 在推送、拉取请求和手动触发时运行语法检查和规则控制仿真；本地通过不等于远端 Actions 已执行成功。

## 15. 推荐实验流程

1. 配置依赖与 SUMO，运行环境演示和自动化测试。
2. 按第 9 节训练多个种子，保存模型和训练、验证日志。
3. 关闭探索，在统一测试种子下评估（第 10 节）。
4. 运行 `plot_results.py` 整理汇总、失败明细和图表。
5. 需要演示时运行 `record_demo.py` 录制视频。
6. 后续调参另设验证集和未见测试集，避免重复利用当前测试结果选择方法。

以上步骤也可由 `run_all.sh` 一次执行（训练到绘图）。

## 16. 实验局限性

1. 路线（目标出口）预先给定，策略只控制加减速和换道，不在线选择出口；三个出口都参与训练，分路线结果不是未见路线的泛化验证。
2. SUMO 执行跟驰和换道安全约束，仿真中的安全结果不等同于真实道路上的安全能力。
3. 错过换道会终止回合，超时为 0 部分由结局定义造成；Q-learning 与神经网络方法的状态表示不同，训练回合数相同也不能把差异直接归因于算法本身。
4. 3 个训练种子、每个场景组合 60 个回合，只支持描述性结论，不支持算法显著优劣的判断。
5. 测试种子 3000–3019 已用于本文分析；进一步调参需另设未见测试集。
6. Extreme 密度只作压力测试，未纳入本轮结果。

## 17. 文档

- [环境接口、奖励与终止条件](docs/environment.md)
- [交通流标定](docs/calibration.md)
- [SUMO 环境配置](docs/sumo_setup.md)
- [视频说明](demo_videos/README.md)
- [图表与汇总数据](results/figures/comparison.csv)
