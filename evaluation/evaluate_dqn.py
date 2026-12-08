"""Evaluate a trained DQN or Double DQN agent with the shared protocol in evaluation/common.py.

Run from the repository root:
    python -m evaluation.evaluate_dqn --algorithm dqn --all-seeds --route all
    python -m evaluation.evaluate_dqn --algorithm double_dqn --train-seed 42 --density all+extreme
    python -m evaluation.evaluate_double_dqn --all-seeds --route all      # shortcut for double_dqn

Default model: results/<algorithm>/seed_<S>/best_checkpoint.pt (best validation); --final-model uses checkpoint.pt.
Output: results/<algorithm>/seed_<S>/evaluation_episodes.csv and evaluation_summary.csv
New (density, route) rows are merged into existing CSV files; add --overwrite to replace them.
"""

import argparse
from pathlib import Path

from evaluation.common import (ROOT, add_common_args, add_train_seed_args, check_args,
                               run_evaluation_for_seeds)
from evaluation.paths import result_dir


def main():
    parser = add_common_args(argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter))
    add_train_seed_args(parser)
    parser.add_argument("--algorithm", choices=("dqn", "double_dqn"), default="dqn")
    parser.add_argument("--model", type=Path, default=None,
                        help="checkpoint path (overrides --train-seed / --all-seeds lookup)")
    parser.add_argument("--hidden-size", type=int, default=64,
                        help="must match training (--hidden-size of train_dqn)")
    parser.add_argument("--final-model", action="store_true",
                        help="use the last model instead of the validation-best one")
    args = parser.parse_args()
    check_args(parser, args)
    if args.model is not None and args.all_seeds:
        parser.error("--model cannot be combined with --all-seeds")

    # Import here so --help works without PyTorch / SUMO installed.
    from algorithms.dqn import DQNAgent
    from algorithms.double_dqn import DoubleDQNAgent

    agent_type = DQNAgent if args.algorithm == "dqn" else DoubleDQNAgent

    experiment_name = args.algorithm

    def load_agent(train_seed):
        model = args.model or result_dir(ROOT / "results", experiment_name, train_seed) / "checkpoint.pt"
        best = model.with_name("best_checkpoint.pt")
        if args.model is None and not args.final_model and best.exists():
            model = best         # 按独立验证种子选出的模型
        if not model.exists():
            raise FileNotFoundError(
                f"找不到模型：{model}\n请先运行 python -m training.train_{args.algorithm}")
        agent = agent_type(hidden_size=args.hidden_size, seed=args.seed,
                           observation_dim=16, action_count=15)
        agent.load(model)        # raises ValueError if algorithm or network size does not match
        return agent

    run_evaluation_for_seeds(args, experiment_name, load_agent)


if __name__ == "__main__":
    main()
