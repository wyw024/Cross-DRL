# 基于深度强化学习的自动驾驶车辆交叉口通行决策研究

## 1. 项目简介

本项目基于 SUMO（Simulation of Urban MObility）构建四岔信号交叉口通行决策环境，研究不同强化学习算法在复杂交通场景下的车辆加减速与换道决策能力。自动驾驶车辆作为主车（Ego Vehicle），以车辆速度、剩余行驶距离、交通信号状态和前车信息构成状态空间，以纵向加速度和换道请求为联合控制动作，在不同交通密度、通行方向和动态交通流条件下完成交叉口通行任务。

项目重点关注通行效率、交通安全性和驾驶行为稳定性。各控制方法使用统一的环境接口、状态空间、动作空间和奖励函数，并通过多随机种子训练、跨交通密度评估、分路线测试和统计分析进行综合比较，为研究强化学习在自动驾驶车辆交叉口通行任务中的应用提供实验基础。

## 2. 研究目标

1. 不同强化学习算法能否在信号交叉口环境中学习有效的通行策略？
2. 交通密度对通行效率和安全性的影响有多大？
3. 强化学习策略在不同通行路线下是否具有一定的泛化能力？
4. 深度强化学习相较于传统规则控制和表格型强化学习，能否取得更好的综合表现？
5. 在保证安全的前提下，车辆能否实现较高的通行效率和较平稳的驾驶行为？

## 3. 仿真环境与任务定义

### 3.1 交叉口环境

主车在北侧进口道 20–80 m 范围内随机位置、随机车道生成，按预先指定的路线直行、左转或右转。三个出口固定，目标出口在每个回合开始前给定，策略不在线选择路线。

| 路线 | 进口道 | 出口方向 |
|---|---|---|
| Straight | `n_s` | `south_out` |
| Left | `n_e` | `east_out` |
| Right | `n_w` | `west_out` |

其他车辆由 SUMO 按设定的交通需求自动生成并进入路网。主车需根据交通信号、前车状态和自身行驶状态选择加减速和换道动作。背景车按概率发车并随机选择路线，场景由种子控制，可复现。

### 3.2 交通密度

| 密度 | 交通流缩放系数 | 说明 |
|---|---:|---|
| Low | 0.5 | 低交通需求 |
| Medium | 1.0 | 基准交通需求 |
| High | 1.5 | 高交通需求 |
| Extreme | 2.0 | 极端压力测试 |

Low、Medium 和 High 用于常规训练与评估；Extreme 用于额外压力测试，不属于已完成独立标定的常规场景。

### 3.3 动作空间

当前任务通过 `--lane-change` 启用 15 个联合动作：0–4 保持车道，5–9 请求向左换道，10–14 请求向右换道；每组对应以下五档加速度。换道仅在北侧进口道且距离停止线至少 30 m 时开放，环境检查相邻车道前后间距，SUMO 再决定是否执行。实际运动仍受 SUMO 的安全规则和车辆动力学约束。

| 动作编号 | 加速度（m/s²） | 含义 |
|---:|---:|---|
| 0 | -3 | 强减速 |
| 1 | -1 | 减速 |
| 2 | 0 | 保持当前速度 |
| 3 | +1 | 加速 |
| 4 | +2 | 较强加速 |

### 3.4 状态空间

当前任务采用 13 维状态向量：前 7 维为车辆与交通信息，后 6 维为目标出口、当前车道和相邻车道可用性。

$$
s_t = [v_t, d_t, l_t, g_t, v_{\text{lead},t}, \Delta v_t, p_t, e_s, e_l, e_r, c_t, u_l, u_r]
$$

| 维度 | 状态变量 | 含义 |
|---:|---|---|
| 0 | Speed | 主车当前速度 |
| 1 | Remaining Distance | 距离交叉口的剩余距离 |
| 2 | Traffic Signal | 交通信号状态 |
| 3 | Leader Gap | 与前车的距离 |
| 4 | Leader Speed | 前车速度 |
| 5 | Relative Speed | 主车与前车的相对速度 |
| 6 | Leader Present | 是否存在前车 |
| 7–9 | Goal Exit | 直行、左转、右转目标的独热编码 |
| 10 | Lane | 北侧入口是否位于车道 1 |
| 11–12 | Safe Adjacent Lane | 左右相邻车道是否通过换道初筛 |

速度、距离和相对速度等变量经过归一化处理。交通信号编码为 Red=0、Yellow=0.5、Green/无即将到达的信号=1。无前车时，前车距离和速度取约定的默认值，并通过 `Leader Present` 区分。

## 4. 控制方法

| 方法 | 说明 |
|---|---|
| Rule-based | 根据交通信号、车辆速度、前车距离等信息执行预设控制逻辑，作为传统控制基准 |
| Q-learning | 表格型强化学习，基于离散状态和动作空间，用 Q 表存储状态-动作价值，通过与环境交互逐步更新 |
| DQN | 使用多层全连接神经网络近似动作价值函数（Q 函数），结合经验回放和目标网络提高训练稳定性 |
| Double DQN | 在 DQN 基础上将动作选择与目标 Q 值评价分离，缓解 DQN 可能出现的 Q 值过估计 |

## 5. 奖励函数

奖励函数综合考虑通行进度、时间消耗、加速度变化、驾驶平顺性、跟车安全性和任务终止结果。每个仿真步的总奖励为：

$$
R_t = R_{\text{progress}} + R_{\text{time}} + R_{\text{acceleration}} + R_{\text{jerk}} + R_{\text{gap}} + R_{\text{ttc}} + R_{\text{terminal}} + R_{\text{lane}}
$$

| 奖励项 | 计算方式 | 作用 |
|---|---|---|
| 通行进度 | $2.0 \times \frac{\text{progress}}{v_{\max}\Delta t}$ | 鼓励车辆向前行驶 |
| 时间惩罚 | $-0.05$ | 减少不必要的等待 |
| 加速度惩罚 | $-0.03 \left(\frac{a}{3}\right)^2$ | 降低过大的加速度 |
| 加加速度惩罚 | $-0.02 \left(\frac{\text{jerk}}{5}\right)^2$ | 改善驾驶平顺性 |
| 安全距离惩罚 | 距离低于安全阈值时触发 | 减少过近跟车 |
| TTC 惩罚 | TTC 小于 3 秒时触发 | 降低追尾风险 |
| 终止奖励 | 根据成功或失败事件计算 | 鼓励安全完成任务 |
| 换道项 | 按换道请求和执行情况计算，见环境代码 `reward_lane` | 约束换道行为 |

安全距离阈值为：

$$
d_{\text{safe}} = \max(5.0,\ 2.0 + 1.5v_t)
$$

存在前车且实际距离小于该阈值时，触发安全距离惩罚；主车相对前车的闭合速度大于 0.1 m/s 且 TTC 小于 3 秒时，触发 TTC 惩罚。

终止事件奖励如下。各项终止惩罚按各自条件独立计算，特定情况下可能叠加。

| 事件 | 奖励 |
|---|---:|
| 成功通过交叉口 | +30 |
| 发生碰撞 | -100 |
| 闯红灯 | -100 |
| 车辆被仿真系统移除（Teleport） | -50 |
| 主车异常消失且未到达目标 | -100 |

奖励函数以当前环境代码为准，训练和评估中保持一致。总回合奖励同时受通行进度、行驶时间、驾驶行为和终止事件影响，不能简单解释为通行时间的线性函数，也不应仅凭它判断碰撞风险或策略安全性。

## 6. 项目结构

```text
Cross-DRL/
├── algorithms/                 # Q-learning、DQN、Double DQN
├── baseline/                   # 规则控制器
├── environment/                # SUMO 环境和路网
├── training/                   # 训练入口
├── evaluation/                 # 评估与统计工具
├── visualization/              # 通用可视化工具
├── tests/                      # 自动化测试
├── models/q_learning_lane/     # 当前正式 Q 表，按训练种子区分
├── results/                    # 正式训练日志、测试结果和 DQN 模型
├── experiments/lane_study_20261202/
│   ├── source/                 # 实验代码快照
│   ├── training/               # 封存训练日志
│   ├── testing/                # 封存测试记录、汇总和失败明细
│   ├── figures/                # 三类对比图
│   ├── logs/                   # 执行日志（包括重试记录）
│   ├── config.json             # 实验设置与代码哈希
│   ├── verification.json       # 模型更新与验证记录
│   └── 实验说明.md
├── demo_videos/                # 三个出口的 20 秒演示
├── docs/                       # 技术文档
├── main.py                     # 规则控制环境演示
├── run.py                      # 交通流统计
└── README.md
```

本轮独立新训练的模型已更新到项目正式目录。使用 `--lane-change` 读取新版；不带此开关仍属于旧版 7 维、5 动作兼容模式。正式模型与实验原件已经核对一致并成功加载，临时备份已清理，历史版本仍可通过 Git 查询。

## 7. 环境配置

项目依赖 Windows 10/11、Python 3.10、SUMO 1.28.0，以及 PyTorch、Gymnasium、TraCI、NumPy、Pandas、Matplotlib。安装 SUMO 并配置 `SUMO_HOME` 后，在项目根目录安装 Python 依赖：

```bash
pip install -r requirements.txt
```

SUMO 安装、Conda 环境创建、环境检查和相关问题排查见 [SUMO 环境配置](docs/sumo_setup.md)。

## 8. 快速运行

### 8.1 环境演示

运行单次演示，观察仿真环境和主车运行过程（不代表强化学习模型的评估结果）：

```bash
python main.py --gui --density medium --route straight
```

若想依次看到直行、左转、右转，以及车辆接近路口、在红灯前停车并在绿灯后继续，可运行：

```bash
python main.py --gui --density low --route all --start-red
```

`--route` 可取值 `straight`、`left`、`right`、`all`；`all` 会依次重开三个回合。演示使用规则控制器控制纵向加速度，路线在回合开始前选定，并非模型实时决定转向。终端会显示信号变化、红灯静止等待步数、目标出口以及是否通过路口。`--start-red` 将初始信号设为南北方向红灯以便复现等待场景；不传时保持原来的随机初始相位。`--density` 可取值 `low`、`medium`、`high`、`extreme`。演示结果不是 DQN 策略成绩。

在 VS Code 中打开本仓库时，选择仓库内的 `.venv/Scripts/python.exe` 作为 Python 解释器。若用 `eclipse-sumo` 安装了 SUMO 程序，演示入口会自动读取其 `SUMO_HOME`；使用独立安装的 SUMO 时，仍按环境配置文档设置该变量。演示入口只需 Gymnasium、NumPy、TraCI、SUMOLib 和 SUMO；训练脚本还需要完整的训练依赖。

本次规则控制器在远离红灯停止线时会先接近路口，再在停车距离内制动；这会改变规则基线的行为。若要与旧版规则基线做数值比较，需要重新运行相同配置的评估。

#### 当前任务：随机起点与安全换道

三个目标出口仍分别固定为 `south_out`、`east_out`、`west_out`；每个回合先指定其中一个，SUMO 路线随之固定，策略不负责在线选出口。新任务会在北侧入口的合法位置（20–80 m）随机生成主车，并随机选择起始车道；背景车继续按概率发车和随机抽取直行/转弯路线。初始信号相位与车流由回合种子控制，可复现。

```powershell
.\.venv\Scripts\python.exe main.py --gui --route all --density low --start-red --random-spawn --lane-change
```

`--lane-change` 启用 13 维目标条件状态与 15 个联合动作：0–4 只控制纵向加速度，5–9 在同一加速度下请求向左换道，10–14 请求向右换道。环境先检查相邻车道前后间距，SUMO 再按安全间距规则决定是否执行。换道只在北侧入口道且离停止线至少 30 m 时开放；红灯、前车和碰撞仍按原环境处理。这个演示使用规则控制器，并不能代表 DQN 已学会换道。

新任务的训练与评估需显式使用 `--lane-change`，例如：

```powershell
python -m training.train_dqn --algorithm dqn --lane-change --density mixed --routes straight left right --episodes 600
python -m evaluation.evaluate_dqn --algorithm dqn --lane-change --train-seed 42 --route all
```

Q-learning 和规则基线评估也支持相同开关。新模型与结果放在 `dqn_lane`、`double_dqn_lane`、`q_learning_lane`、`rule_based_lane` 目录；旧的 7 维、5 动作模型仍使用原目录，不能直接用于新任务。评估输出增加换道请求、完成和初筛拒绝次数；`action_0_ratio` 至 `action_4_ratio` 仍只汇总纵向加速度档位。通过出口的判断仍是进入指定出口道路，不代表已驶完整条道路。正式报告应在独立种子和不同密度下汇报通过率、碰撞率、闯红灯率与换道结果。

### 8.2 交通流统计

```bash
python run.py --gui --steps 1000 --seed 42
```

相关结果可输出到 `results/csv/queues.csv`，具体输出字段以实际运行脚本为准。

### 8.3 网络构建

项目已包含可用网络文件时无需重复构建。如需重新生成，先确认所需配置文件和路网输入文件存在，再运行：

```bash
python build_network.py
```

## 9. 模型训练

### 9.1 本轮设置

| 参数 | 设置 |
|---|---|
| 学习算法 | Q-learning、DQN、Double DQN |
| 训练种子 | 42、43、44 |
| 每个模型训练回合 | 200 |
| 训练密度 | Low、Medium、High 混合采样 |
| 目标出口 | 直行、左转、右转混合采样 |
| 最大回合步数 | 300 |
| 观测与动作 | 13 维观测、15 个动作 |

共完成 9 个独立训练模型、1800 个训练回合。本轮从头训练，没有加载旧版模型续训。训练日志位于 `experiments/lane_study_20261202/training/`。

### 9.2 单独训练

```bash
python -m training.train_q_learning --lane-change --seeds 42 43 44 --episodes 200 --density mixed --routes straight left right
python -m training.train_dqn --algorithm dqn --lane-change --seeds 42 43 44 --episodes 200 --density mixed --routes straight left right
python -m training.train_dqn --algorithm double_dqn --lane-change --seeds 42 43 44 --episodes 200 --density mixed --routes straight left right
```

这些命令从头训练并更新正式目录中相同算法和种子的模型、日志，不会自动接着现有模型训练。封存实验目录用于保留本轮依据；重新开展研究时应另设实验目录。200 回合是本轮比较设置，并不说明模型已经收敛。

```bash
python -m training.train_q_learning --help
python -m training.train_dqn --help
```

## 10. 模型评估

评估关闭探索，使用统一测试种子。训练与测试记录分开保存。

| 参数 | 设置 |
|---|---|
| 测试种子 | 1000–1019 |
| 每种密度与出口组合 | 20 回合 |
| 常规密度 | Low、Medium、High |
| 目标出口 | Straight、Left、Right |
| 每个模型测试回合 | 180 |
| 每种学习算法测试回合 | 540（3 个训练种子） |
| 规则基线测试回合 | 180 |
| 总测试回合 | 1800 |

```bash
python -m evaluation.evaluate_q_learning --lane-change --all-seeds --density all --route all --episodes 20 --seed 1000
python -m evaluation.evaluate_dqn --algorithm dqn --lane-change --all-seeds --density all --route all --episodes 20 --seed 1000
python -m evaluation.evaluate_dqn --algorithm double_dqn --lane-change --all-seeds --density all --route all --episodes 20 --seed 1000
python -m evaluation.evaluate_rule_based --lane-change --density all --route all --episodes 20 --seed 1000
```

评估命令更新 `results/*_lane/` 中对应结果。完整封存记录见 [测试索引](experiments/lane_study_20261202/testing/README.md)。同一场景在不同训练种子间重复使用，540 次评估不能当作 540 个独立场景。Extreme 密度未纳入本轮结果。

## 11. 评价指标

| 类别 | 指标 |
|---|---|
| 通行效率 | 回合奖励、成功回合通行时间、平均速度、停车步数 |
| 安全性 | 安全通行率、碰撞率、闯红灯率、超时率、传送率、最小跟车距离 |
| 换道行为 | 换道请求、实际完成和初筛拒绝次数 |
| 平顺性 | 急减速步数及加速度、加加速度相关统计 |

通过定义为进入指定出口道路且没有碰撞、闯红灯或传送，不代表驶完整条出口道路。通行时间仅统计成功回合，需结合成功率解释。换道次数并非越多越好。

## 12. 多随机种子统计与测试结果

| 方法 | 测试次数 | 安全通过 | 通行率 | 超时次数 |
|---|---:|---:|---:|---:|
| Q-learning | 540 | 360 | 66.7% | 180 |
| DQN | 540 | 316 | 58.5% | 224 |
| Double DQN | 540 | 335 | 62.0% | 205 |
| Rule-based | 180 | 180 | 100.0% | 0 |

共 609 次失败，全部为超时。未观察到碰撞或闯红灯，但 SUMO 保留安全约束，不能将安全结果全部归因于学习策略。规则基线在本轮条件下优于三个学习方法。

| 方法 | 三个训练种子的通行率均值 ± 标准差 |
|---|---:|
| Q-learning | 66.7% ± 3.5% |
| DQN | 58.5% ± 5.5% |
| Double DQN | 62.0% ± 19.8% |

逐模型结果、密度与路线组合、全部失败案例分别存放于 `per_training_seed.csv`、`per_scenario.csv`、`failures.csv`。这是描述性比较，不构成算法显著优于其他方法的结论。

## 13. 结果可视化

### 13.1 训练曲线

![训练曲线](experiments/lane_study_20261202/figures/training_curves.png)

训练包含探索动作，应与关闭探索的测试结果分开解读。

### 13.2 测试比较

![测试比较](experiments/lane_study_20261202/figures/test_comparison.png)

### 13.3 分场景比较

![分场景比较](experiments/lane_study_20261202/figures/scenario_comparison.png)

完整说明见 [实验报告](experiments/lane_study_20261202/实验说明.md)。以下命令根据封存测试记录重新生成图表和汇总，并更新该实验报告：

```bash
python experiments/lane_study_20261202/generate_report.py
```

## 14. 视频演示

演示使用 Q-learning 的训练种子 42、中交通密度、测试种子 1000。Q-learning 在三个训练种子平均通行率上表现最好，但单个模型最高成绩并不属于它。

| 目标出口 | 视频 | 长度 |
|---|---|---:|
| 直行 | [播放](demo_videos/q_learning_seed42_medium_straight_test1000.mp4) | 20 秒 |
| 左转 | [播放](demo_videos/q_learning_seed42_medium_left_test1000.mp4) | 20 秒 |
| 右转 | [播放](demo_videos/q_learning_seed42_medium_right_test1000.mp4) | 20 秒 |

每段 100 帧、5 fps，保持原来的 5 倍仿真时间播放速度。单回合连续录制，不含慢放、静帧补时或多回合拼接。主车通过出口后由 SUMO 接管，继续展示后续交通；离开地图后镜头回到路口。视频均为选取的成功案例，不能代表完整测试集。

设置 `SUMO_HOME` 并安装录制依赖后，可重新生成：

```bash
pip install imageio imageio-ffmpeg Pillow
python experiments/lane_study_20261202/record_continuous_demos.py
```

需有可用图形界面；同名视频会被替换。

## 15. 自动化测试

```bash
python -m unittest discover -s tests -v
```

本次提交前 19 项测试通过，覆盖三条路线、随机场景复现、换道执行和拒绝、红灯停止线、结果合并与训练辅助功能。另核对 9 个正式模型的 SHA-256 与实验原件一致并成功加载，以及 27 个训练、评估文件与原件一致。验证记录见 `experiments/lane_study_20261202/verification.json`。

GitHub Actions 在推送、拉取请求和手动触发时运行现有检查；本地验证通过不等于远端 Actions 已执行成功。

## 16. 推荐实验流程

1. 配置依赖与 SUMO，运行环境演示和自动化测试。
2. 明确任务模式，当前实验使用 `--lane-change`。
3. 独立训练多个种子，保存模型和训练日志。
4. 关闭探索，在统一测试场景下评估。
5. 分开整理训练记录、测试记录、失败明细及图表。
6. 核对模型文件和统计结果，再更新正式目录并提交 Git。
7. 后续调参另设验证集和最终测试集，避免重复利用当前测试结果选择方法。

## 17. 实验局限性

1. 当前实现加减速和离散换道请求，尚无连续横向轨迹规划或自主出口决策；路线预先给定，目标出口已纳入状态。
2. 三个出口都参与训练，本轮分路线测试不能视为未见路线泛化验证。
3. 学习算法存在较多超时，左转和右转表现仍需改善；200 回合不足以证明收敛。
4. SUMO 执行安全约束，仿真安全结果不等同于真实道路安全能力。
5. 当前测试结果已用于比较算法和选择演示模型；后续优化后的最终结论需要新的未见测试场景。

## 18. 文档

- [当前实验报告](experiments/lane_study_20261202/实验说明.md)
- [测试数据索引](experiments/lane_study_20261202/testing/README.md)
- [正式结果目录](results/README.md)
- [视频说明](demo_videos/README.md)
- [SUMO 环境配置](docs/sumo_setup.md)
- [环境接口与奖励函数](docs/environment_interface.md)
- [交通流标定](docs/calibration.md)
- [实验设计与评估协议](docs/experiment_protocol.md)

部分历史技术文档描述旧版纵向控制任务；当前换道任务以本 README、封存实验配置及代码为准。
