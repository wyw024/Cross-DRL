#!/usr/bin/env bash
# 完整复现流程：训练 -> 评估 -> 汇总图表。在仓库根目录运行，需已设置 SUMO_HOME。
set -e
SEEDS="42 43 44"
EPISODES=800

python -m training.train_q_learning --seeds $SEEDS --episodes $EPISODES
python -m training.train_dqn --algorithm dqn --seeds $SEEDS --episodes $EPISODES
python -m training.train_dqn --algorithm double_dqn --seeds $SEEDS --episodes $EPISODES

python -m evaluation.evaluate_q_learning --all-seeds --episodes 20 --seed 3000 --overwrite
python -m evaluation.evaluate_dqn --algorithm dqn --all-seeds --episodes 20 --seed 3000 --overwrite
python -m evaluation.evaluate_dqn --algorithm double_dqn --all-seeds --episodes 20 --seed 3000 --overwrite
python -m evaluation.evaluate_rule_based --episodes 20 --seed 3000 --overwrite

python -m visualization.plot_results
