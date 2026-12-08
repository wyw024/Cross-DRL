"""Evaluate a trained Q-learning agent with the shared protocol in evaluation/common.py.

Run from the repository root:
    python -m evaluation.evaluate_q_learning --all-seeds --route all
    python -m evaluation.evaluate_q_learning --train-seed 42 --density all+extreme
    python -m evaluation.evaluate_q_learning --model models/q_learning/seed_42/q_table.npz

默认读取验证通行率最高的 Q 表 models/q_learning/seed_<S>/best_val_q_table.npz；
--final-model 改用最后一回合的 q_table.npz。
Output: results/q_learning/seed_<S>/evaluation_episodes.csv and evaluation_summary.csv
New (density, route) rows are merged into existing CSV files; add --overwrite to replace them.
"""

import argparse
from pathlib import Path

from algorithms.q_learning import QLearningAgent
from evaluation.common import (add_common_args, add_train_seed_args, check_args,
                               run_evaluation_for_seeds)
from evaluation.paths import q_table_path


def main():
    parser = add_common_args(argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter))
    add_train_seed_args(parser)
    parser.add_argument("--model", type=Path, default=None,
                        help="Q-table .npz file (overrides --train-seed / --all-seeds lookup)")
    parser.add_argument("--final-model", action="store_true",
                        help="use the last model instead of the validation-best one")
    args = parser.parse_args()
    check_args(parser, args)
    if args.model is not None and args.all_seeds:
        parser.error("--model cannot be combined with --all-seeds")

    experiment = "q_learning"

    def load_agent(train_seed):
        models_root = Path(__file__).resolve().parents[1] / "models" / experiment
        model = args.model or q_table_path(train_seed, models_root=models_root)
        best = model.with_name("best_val_q_table.npz")
        if args.model is None and not args.final_model and best.exists():
            model = best         # 按独立验证种子选出的模型
        if not model.exists():
            raise FileNotFoundError(f"找不到模型：{model}\n请先运行 python -m training.train_q_learning")
        agent = QLearningAgent(seed=args.seed)
        agent.load(model)
        agent.epsilon = 0.0      # greedy evaluation; select_action(training=False) also ignores it
        return agent

    run_evaluation_for_seeds(args, experiment, load_agent)


if __name__ == "__main__":
    main()
