

# 基于深度强化学习的自动驾驶车辆交叉口通行决策研究

## 1. 项目简介

本项目基于 SUMO（Simulation of Urban MObility）构建四岔信号交叉口通行决策环境，研究不同强化学习算法在复杂交通场景下的车辆纵向控制能力。自动驾驶车辆作为主车（Ego Vehicle），以车辆速度、剩余行驶距离、交通信号状态和前车信息构成状态空间，以纵向加速度为控制动作，在不同交通密度、通行方向和动态交通流条件下完成交叉口通行任务。

项目重点关注通行效率、交通安全性和驾驶行为稳定性。各控制方法使用统一的环境接口、状态空间、动作空间和奖励函数，并通过多随机种子训练、跨交通密度评估、路线泛化测试和统计分析进行综合比较，为研究强化学习在自动驾驶车辆交叉口通行任务中的应用提供实验基础。

## 2. 研究目标

1. 不同强化学习算法能否在信号交叉口环境中学习有效的通行策略？
2. 交通密度对通行效率和安全性的影响有多大？
3. 强化学习策略在不同通行路线下是否具有一定的泛化能力？
4. 深度强化学习相较于传统规则控制和表格型强化学习，能否取得更好的综合表现？
5. 在保证安全的前提下，车辆能否实现较高的通行效率和较平稳的驾驶行为？

## 3. 仿真环境与任务定义

### 3.1 交叉口环境

主车从北侧进口道进入四岔信号交叉口，按预先指定的路线直行、左转或右转。

| 路线 | 进口道 | 出口方向 |
|---|---|---|
| Straight | `n_s` | `south_out` |
| Left | `n_e` | `east_out` |
| Right | `n_w` | `west_out` |

其他车辆由 SUMO 按设定的交通需求自动生成并进入路网。主车需根据交通信号、前车状态和自身行驶状态选择纵向控制动作。

### 3.2 交通密度

| 密度 | 交通流缩放系数 | 说明 |
|---|---:|---|
| Low | 0.5 | 低交通需求 |
| Medium | 1.0 | 基准交通需求 |
| High | 1.5 | 高交通需求 |
| Extreme | 2.0 | 极端压力测试 |

Low、Medium 和 High 用于常规训练与评估；Extreme 用于额外压力测试，不属于已完成独立标定的常规场景。

### 3.3 动作空间

主车采用离散纵向加速度控制，实际运动仍受 SUMO 车辆动力学、速度限制和仿真环境约束。

| 动作编号 | 加速度（m/s²） | 含义 |
|---:|---:|---|
| 0 | -3 | 强减速 |
| 1 | -1 | 减速 |
| 2 | 0 | 保持当前速度 |
| 3 | +1 | 加速 |
| 4 | +2 | 较强加速 |

### 3.4 状态空间

环境采用 7 维连续状态向量：

$$
s_t = [v_t, d_t, l_t, g_t, v_{\text{lead},t}, \Delta v_t, p_t]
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
R_t = R_{\text{progress}} + R_{\text{time}} + R_{\text{acceleration}} + R_{\text{jerk}} + R_{\text{gap}} + R_{\text{ttc}} + R_{\text{terminal}}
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
│
├── environment/
│   ├── sumo_env.py
│   └── ...
│
├── training/
│   ├── common.py
│   ├── train_q_learning.py
│   └── train_dqn.py
│
├── evaluation/
│   ├── common.py
│   ├── paths.py
│   ├── evaluate_rule_based.py
│   ├── evaluate_q_learning.py
│   ├── evaluate_dqn.py
│   ├── aggregate_seeds.py
│   └── ...
│
├── visualization/
│   ├── plot_results.py
│   ├── record_demo.py
│   └── ...
│
├── tests/
│   └── ...
│
├── docs/
│   ├── environment_interface.md
│   ├── experiment_protocol.md
│   ├── calibration.md
│   └── sumo_setup.md
│
├── results/
├── models/
├── main.py
├── run.py
├── run_experiments.py
├── build_network.py
├── check_results.py
├── compare_algorithms.py
├── plot_results.py
└── README.md
```

具体文件以仓库实际内容为准。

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

#### 随机起点与安全换道（可选任务）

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

统一实验入口 `run_experiments.py` 用于组织多个算法、多个训练随机种子、模型评估和结果分析。

### 9.1 完整实验

```bash
python run_experiments.py --seeds 42 43 44 --episodes 600 --eval-episodes 50 --eval-density all+extreme --jobs 3
```

该命令用种子 42、43、44 训练 Q-learning、DQN 和 Double DQN，每个算法每个种子训练 600 个 episode，共 3 × 3 × 600 = 5400 个。训练采用混合交通密度和直行、左转、右转三种路线，各回合按场景采样机制选择密度和路线，以提高策略对不同交通条件的适应能力。评估覆盖 Low、Medium、High 和 Extreme，每种密度-路线组合执行 50 个 episode。实验使用 3 个并行任务。

实验入口的常用参数见 [实验设计与评估协议](docs/experiment_protocol.md) 第 11 节。如需先检查实验配置和执行计划（不能代替完整实验运行），加上 `--dry-run`：

```bash
python run_experiments.py --seeds 42 43 44 --episodes 600 --eval-episodes 50 --eval-density all+extreme --jobs 3 --dry-run
```

### 9.2 快速测试

```bash
python run_experiments.py --quick
```

快速模式使用较少的训练和评估回合，适合检查代码、依赖和实验流程能否正常运行，不适合得出正式实验结论。

### 9.3 单独训练

```bash
# Q-learning
python training/train_q_learning.py --seeds 42 43 44 --episodes 600 --density mixed --routes straight left right

# DQN
python training/train_dqn.py --algorithm dqn --seeds 42 43 44 --episodes 600 --density mixed --routes straight left right

# Double DQN
python training/train_dqn.py --algorithm double_dqn --seeds 42 43 44 --episodes 600 --density mixed --routes straight left right
```

网络结构、训练回合数、学习率、折扣因子和经验回放容量可通过对应训练脚本的命令行参数调整。查看参数：

```bash
python training/train_q_learning.py --help
python training/train_dqn.py --help
```

如果找不到模型文件，检查训练是否完成，以及模型是否保存在对应算法和训练种子的目录下；保存路径和相关参数可通过上述帮助信息确认。

## 10. 模型评估

评估阶段采用贪心策略，不进行探索动作采样；各算法使用相同的测试种子，以提高比较公平性。默认设置如下：

| 参数 | 设置 |
|---|---|
| 评估回合数 | 每个密度-路线组合 50 个 episode |
| 最大步数 | 300 |
| 测试随机种子起点 | 1000 |
| 路线 | Straight、Left、Right |
| 常规密度 | Low、Medium、High |
| 压力测试密度 | Extreme |

`all` 表示评估 Low、Medium 和 High；`all+extreme` 表示额外增加 Extreme 压力测试。

单独运行评估脚本时，可指定训练随机种子、评估回合数、测试随机种子起点、交通密度、主车路线、是否评估全部训练种子，以及是否覆盖已有结果。查看各脚本支持的参数：

```bash
python evaluation/evaluate_q_learning.py --help
python evaluation/evaluate_dqn.py --help
python evaluation/evaluate_rule_based.py --help
```

评估结果默认按算法、交通密度和路线合并，避免重复运行时覆盖已有结果。如需重新生成完整结果，可使用 `--overwrite`（结果没有按预期更新时，先确认是否使用了该参数）；使用前应备份需要保留的历史评估数据。

训练阶段包含探索动作，并可能采用混合交通场景；评估阶段通常使用贪心策略和独立测试随机种子。两者统计条件不同，训练奖励与评估奖励不应直接作为相同实验条件下的结果比较。

## 11. 评价指标

| 类别 | 指标 |
|---|---|
| 通行效率 | Episode Reward（回合累计奖励）、Pass Time（通行时间）、Mean Speed（平均速度）、Stopped Steps（停车或低速等待步数） |
| 安全性 | Safe Pass Rate（安全通行率）、Collision Rate（碰撞率）、Red-light Violation Rate（闯红灯率）、Timeout Rate（超时率）、Teleport Rate（车辆被移除比例）、Minimum Leader Gap（最小前车距离） |
| 驾驶平顺性 | Hard Brake Steps（急减速相关步数）、Acceleration（加速度变化情况）、Jerk（加加速度变化情况） |

安全通行率同时提供 Wilson 95% 置信区间。当样本全部成功或全部失败时，置信区间比单纯报告 0% 或 100% 更能合理表达有限样本下的不确定性。

## 12. 多随机种子统计分析

项目使用多个训练随机种子重复训练，以降低单次训练的偶然性，因此多种子统计结果比单次训练结果更适合用于算法比较。汇总命令：

```bash
python evaluation/aggregate_seeds.py
```

汇总文件默认保存为 `results/comparison/multi_seed_summary.csv`，提供跨训练随机种子的均值、标准差等统计结果，可作为正式实验报告的主要数据来源。多种子结果应报告均值和标准差。

检查已有评估结果和相关数据、进行算法比较：

```bash
python check_results.py
python compare_algorithms.py

# 查看比较脚本参数
python compare_algorithms.py --help
```

算法间显著性比较由 `compare_algorithms.py` 等分析工具完成，包括 Wilcoxon 配对符号秩检验、针对安全通行结果的精确配对二项检验或 McNemar 检验、Holm-Bonferroni 多重比较校正以及实际意义阈值判断。

需要注意：单次 `compare_algorithms` 比较针对指定的训练种子（默认通常为最小训练种子）。讨论跨训练种子的总体差异时应结合 `multi_seed_summary.csv`，不能将单个种子的检验结果直接解释为跨训练种子的统计结论。

## 13. 结果可视化

项目支持训练曲线、算法比较、路线泛化和安全性分析等可视化。常见图表包括各算法的训练奖励曲线、多随机种子训练曲线及标准差范围、不同交通密度下的通行效率比较、不同路线下的算法表现比较、安全通行率及其 Wilson 95% 置信区间、效率与安全性权衡图，以及 Route Generalization 路线泛化图。

```bash
python visualization/plot_results.py
```

具体参数以脚本的 `--help` 输出为准。部分路线或场景缺少评估数据时，应检查对应算法、密度和路线是否完成评估，并重新运行缺失的评估任务；缺失数据应明确标记，不能按零值绘制或当作 0 参与算法比较。

## 14. 视频演示

两个录制脚本都使用 SUMO-GUI 和 OpenCV，需在项目根目录、有图形界面的环境中运行。

| 脚本 | 主车控制方式 | 用途 |
|---|---|---|
| `visualization/record_policy.py` | 训练好的 Q-learning、DQN 或 Double DQN 模型（贪心策略） | 展示模型表现 |
| `visualization/record_demo.py` | 固定输出强加速动作，并临时将信号灯设为全红 | 展示仿真环境，不代表模型表现 |

### 14.1 模型表现视频

```bash
# DQN（默认训练种子 42、medium 密度、直行、测试种子 1000）
python -m visualization.record_policy --algorithm dqn

# 指定训练种子、密度和路线
python -m visualization.record_policy --algorithm double_dqn --train-seed 43 --density high --route left

# 批量录制：3 种算法 × 3 条路线，共 9 个视频
python -m visualization.record_policy --algorithm q_learning dqn double_dqn --route straight left right

# 指定模型文件（只能配一个 --algorithm）
python -m visualization.record_policy --algorithm q_learning --model models/q_learning/seed_44/best_q_table.npz
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--algorithm` | 必填 | `q_learning`、`dqn`、`double_dqn`，可多选 |
| `--train-seed` | 42 | 使用哪个训练种子的模型 |
| `--model` | 无 | 模型文件路径，优先于 `--train-seed` |
| `--density` | medium | `low`、`medium`、`high`、`extreme`，可多选 |
| `--route` | straight | `straight`、`left`、`right`，可多选 |
| `--seed` | 1000 | 测试随机种子，可多选 |
| `--max-steps` | 300 | 回合最大步数 |
| `--fps` | 5 | 播放帧率；1 帧对应仿真 1 秒，5 即 5 倍速 |
| `--hold` | 2 | 结尾画面停留秒数 |
| `--zoom` | 800 | 视角缩放，数值越大越近 |
| `--width`、`--height` | 1280、720 | 视频分辨率 |
| `--hidden-size` | 64 | DQN / Double DQN 网络宽度，需与训练一致 |
| `--output-dir` | `results/figures/policy_videos/` | 输出目录 |

视频文件名为 `<算法>_train<训练种子>_<密度>_<路线>_test<测试种子>.mp4`（使用 `--model` 时，`train<训练种子>` 换成模型文件名），同名文件会被覆盖。画面叠加时间、车速、模型请求的加速度与实际加速度、信号灯、到停止线距离、前车间距、累计奖励和回合结果。

录制脚本与评估脚本使用同一套回合流程。模型、密度、路线、测试种子和 `--max-steps` 相同时，结果可与 `evaluation_episodes.csv` 中的对应行核对。Q-learning 遇到多个动作 Q 值相同时会随机选择，因此批量评估中靠后的回合可能与单独录制的结果略有差异。

解读视频时需注意：

- 环境保留了 SUMO 默认的速度安全检查，红灯前停车、避让前车等行为可能由 SUMO 修正动作实现（表现为请求加速度与实际加速度不一致），不能全部归因于模型。
- 单个视频只代表一个回合，不能替代系统化模型评估。

### 14.2 环境演示视频

```bash
python visualization/record_demo.py
```

默认输出到 `results/figures/intersection_demo.mp4`。

## 15. 自动化测试

```bash
python -m unittest discover -s tests -v
```

部分工具测试不需要启动 SUMO 或加载 PyTorch 模型，可用于检查数据处理、实验管理和结果分析功能。涉及 SUMO 或 PyTorch 的测试，需确保当前 Python 环境已安装对应依赖。

## 16. 推荐实验流程

1. 检查 Python 和 SUMO 环境。
2. 检查 SUMO 网络和交通流文件。
3. 运行单次环境演示。
4. 执行自动化测试。
5. 使用快速模式检查完整训练和评估流程。
6. 使用多个训练随机种子开展正式训练。
7. 在统一测试种子下评估不同算法。
8. 汇总多训练种子结果。
9. 执行统计显著性和实际意义分析。
10. 生成训练曲线、算法比较图和路线泛化图。
11. 检查结果文件和模型文件是否完整。
12. 根据实验数据撰写结论。

## 17. 实验局限性

1. 研究对象是仿真环境中的单车纵向控制，未实现完整的横向轨迹规划和自主路线决策。
2. 主车路线在回合开始前确定，路线信息未直接纳入状态空间。
3. Extreme 密度主要用于压力测试，其交通需求尚未经过与常规密度相同的独立标定。
4. SUMO 仿真结果不能直接等同于真实道路环境下的车辆安全性能。
5. 安全距离、TTC 和安全通行率等指标需结合场景设置和样本量解释。

## 18. 文档

详细技术说明见 `docs/`：

- [SUMO 环境配置](docs/sumo_setup.md)
- [环境接口与奖励函数](docs/environment_interface.md)
- [交通流标定](docs/calibration.md)
- [实验设计与评估协议](docs/experiment_protocol.md)

