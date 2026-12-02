# 当前正式训练与测试结果

本轮模型来自 `experiments/lane_study_20261202`，每个算法使用 42、43、44 三个训练种子，各训练 200 回合。它们是独立新训练的模型，不是从旧版继续训练。

- `q_learning_lane/seed_*/`：训练日志、逐回合测试、场景汇总；Q 表在 `models/q_learning_lane/seed_*/`。
- `dqn_lane/seed_*/`、`double_dqn_lane/seed_*/`：checkpoint、训练日志、逐回合测试和场景汇总。
- `rule_based_lane/`：无需训练的规则基线测试。
- 完整比较、失败明细及图表见 [实验报告](../experiments/lane_study_20261202/实验说明.md) 和 [测试索引](../experiments/lane_study_20261202/testing/README.md)。

上述目录已更新为本轮结果；9 个正式模型已通过与实验原件的 SHA-256 一致性检查并成功加载，27 个训练及测试文件逐字节核对通过，临时备份已按要求移除。旧版 5 动作模型与新版 15 动作模型不兼容，因此保留旧版路径，使用 `--lane-change` 读取新版正式模型。
