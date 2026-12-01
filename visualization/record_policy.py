# -*- coding: utf-8 -*-
"""Record SUMO-GUI videos of trained Q-learning / DQN / Double DQN policies.

The loaded model drives the ego car greedily (no exploration). Episodes run through
evaluation.common.run_episode, i.e. the same protocol as the evaluate_*.py scripts,
and the traffic signal is never overridden.

Run from the repository root:
    python -m visualization.record_policy --algorithm dqn
    python -m visualization.record_policy --algorithm double_dqn --train-seed 43 --density high --route left
    python -m visualization.record_policy --algorithm q_learning dqn double_dqn --route straight left right

Every combination of --algorithm x --density x --route x --seed gives one video:
    results/figures/policy_videos/<algorithm>_train42_<density>_<route>_test<seed>.mp4

One video frame is one simulation step (1 s), so --fps 5 plays at 5x real time.
To match a row of evaluation_episodes.csv, use the same density, route, test seed
and --max-steps.
"""

import argparse
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from evaluation.common import (DEFAULT_MAX_STEPS, DEFAULT_TEST_SEED, DENSITY_ORDER, ROOT,
                               ROUTES, run_episode)
from evaluation.paths import q_table_path, result_dir

ALGORITHMS = ("q_learning", "dqn", "double_dqn")
ALGORITHM_NAMES = {"q_learning": "Q-learning", "dqn": "DQN", "double_dqn": "Double DQN"}
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def model_path(algorithm, train_seed):
    if algorithm == "q_learning":
        return q_table_path(train_seed)
    return result_dir(ROOT / "results", algorithm, train_seed) / "checkpoint.pt"


def load_agent(algorithm, path, hidden_size, seed):
    """Same loading rules as the evaluate_*.py scripts."""
    if algorithm == "q_learning":
        from algorithms.q_learning import QLearningAgent
        # The seed only matters for breaking ties between equal Q values.
        agent = QLearningAgent(seed=seed)
        agent.load(path)
        agent.epsilon = 0.0
        return agent
    from algorithms.double_dqn import DoubleDQNAgent
    from algorithms.dqn import DQNAgent
    agent_type = DQNAgent if algorithm == "dqn" else DoubleDQNAgent
    agent = agent_type(hidden_size=hidden_size, seed=seed)
    agent.load(path)
    return agent


# ---------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------

def wait_for_screenshot(path, timeout=10.0):
    """Wait until SUMO-GUI has finished writing a screenshot."""
    start, last_size = time.time(), -1
    while time.time() - start < timeout:
        size = path.stat().st_size if path.exists() else 0
        if size > 0 and size == last_size:
            return True
        last_size = size
        time.sleep(0.03)
    return False


def read_image(path):
    """cv2.imread fails on non-ASCII Windows paths, so decode from bytes."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def draw_panel(image, lines, origin, scale):
    """Draw text lines on a translucent dark box."""
    line_height = int(34 * scale)
    pad = int(14 * scale)
    width = max(cv2.getTextSize(text, FONT, 0.7 * scale, 1)[0][0] for text, _ in lines) + 2 * pad
    height = line_height * len(lines) + pad
    x, y = origin
    box = image[y:y + height, x:x + width]
    box[:] = (box * 0.25).astype(np.uint8)
    for i, (text, color) in enumerate(lines):
        cv2.putText(image, text, (x + pad, y + line_height * (i + 1)), FONT, 0.7 * scale,
                    color, 1, cv2.LINE_AA)


class RecordingEnv:
    """Wraps IntersectionEnv and saves one annotated frame after every step."""

    WHITE, GREY, GREEN, YELLOW, RED = ((255, 255, 255), (190, 190, 190), (90, 220, 90),
                                       (0, 215, 255), (80, 80, 255))

    def __init__(self, env, writer, frame_dir, size, zoom, title):
        self.env, self.writer, self.frame_dir = env, writer, frame_dir
        self.size, self.zoom, self.title = size, zoom, title
        self.view = None
        self.frames = 0
        self.total_reward = 0.0
        self.last_image = None

    def __getattr__(self, name):          # run_episode also reads env.current_leader_gap
        return getattr(self.env, name)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        gui = self.env.connection.gui
        views = gui.getIDList()
        if not views:
            raise RuntimeError("SUMO-GUI 没有可用的视图")
        self.view = views[0]
        gui.setSchema(self.view, "real world")
        gui.trackVehicle(self.view, "ego")
        gui.setZoom(self.view, self.zoom)
        self.total_reward = 0.0
        return observation, info

    def step(self, action):
        width, height = self.size
        path = self.frame_dir / f"{self.frames:05d}.png"
        # The request is executed during the next simulationStep(), inside env.step().
        self.env.connection.gui.screenshot(self.view, str(path), width=width, height=height)
        result = self.env.step(action)
        _, reward, _, truncated, info = result
        self.total_reward += float(reward)

        if not wait_for_screenshot(path):
            raise RuntimeError(f"没有生成 SUMO-GUI 截图：{path}")
        image = read_image(path)
        if image is None:
            raise RuntimeError(f"无法读取截图：{path}")
        path.unlink()
        if (image.shape[1], image.shape[0]) != self.size:
            image = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)

        self._annotate(image, info, truncated)
        self.writer.write(image)
        self.frames += 1
        self.last_image = image
        return result

    def _annotate(self, image, info, truncated):
        scale = 0.8 * self.size[1] / 720
        signal = info.get("current_signal")
        signal_color = {"red": self.RED, "yellow": self.YELLOW, "green": self.GREEN}.get(signal, self.GREY)
        before_line = (info.get("remaining_distance_m") or 0) > 0
        distance = f"{info['remaining_distance_m']:.1f} m" if before_line else "passed stop line"
        gap = f"{info['leader_gap_m']:.1f} m" if info.get("leader_present") else "no leader"

        if info.get("collision"):
            status, status_color = "COLLISION", self.RED
        elif info.get("red_light_violation"):
            status, status_color = "RED LIGHT VIOLATION", self.RED
        elif info.get("teleported"):
            status, status_color = "TELEPORTED", self.RED
        elif info.get("passed_intersection"):
            status, status_color = "PASSED", self.GREEN
        elif truncated:
            status, status_color = "TIMEOUT", self.YELLOW
        elif not info.get("ego_present", True):
            status, status_color = "EGO REMOVED", self.RED
        else:
            status, status_color = "driving", self.WHITE

        draw_panel(image, [
            (self.title[0], self.WHITE),
            (self.title[1], self.GREY),
            (f"Time     {info.get('step', 0)} s", self.WHITE),
            (f"Speed    {info.get('speed_m_s', 0.0):.2f} m/s", self.WHITE),
            (f"Action   {info.get('requested_acceleration', 0.0):+.0f} m/s^2 "
             f"(actual {info.get('actual_acceleration_m_s2', 0.0):+.2f})", self.WHITE),
            (f"Signal   {signal if before_line and signal else '-'}",
             signal_color if before_line else self.GREY),
            (f"To line  {distance}", self.WHITE),
            (f"Gap      {gap}", self.WHITE),
            (f"Reward   {self.total_reward:.2f}", self.WHITE),
            (f"Status   {status}", status_color),
        ], origin=(int(16 * scale), int(16 * scale)), scale=scale)
        draw_panel(image, [("EGO = red car (view centre)", self.WHITE)],
                   origin=(self.size[0] - int(330 * scale), self.size[1] - int(64 * scale)), scale=scale)


# ---------------------------------------------------------------------------
# one video
# ---------------------------------------------------------------------------

def record_video(agent, algorithm, train_label, density, route, seed, args, output):
    from environment.sumo_env import IntersectionEnv, STEP_LENGTH

    output.parent.mkdir(parents=True, exist_ok=True)
    size = (args.width, args.height)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"视频编码器无法打开：{output}")

    env = IntersectionEnv(render_mode="human", max_steps=args.max_steps,
                          traffic_density=density, gui_delay_ms=0,
                          gui_quit_on_end=True)   # otherwise env.close() waits for the window
    title = (f"{ALGORITHM_NAMES[algorithm]} | {train_label}",
             f"density={density}  route={route}  test seed={seed}")
    try:
        with tempfile.TemporaryDirectory(prefix="frames_", dir=output.parent,
                                         ignore_cleanup_errors=True) as frame_dir:
            recorder = RecordingEnv(env, writer, Path(frame_dir), size, args.zoom, title)
            try:
                record = run_episode(recorder, agent, algorithm, density, route,
                                     episode=1, seed=seed, step_seconds=STEP_LENGTH)
                # Hold the final scene so the outcome can be read.
                for _ in range(int(round(args.hold * args.fps))):
                    writer.write(recorder.last_image)
            finally:
                env.close()      # release SUMO before the temporary directory is removed
    finally:
        writer.release()
    return record, recorder.frames


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algorithm", nargs="+", choices=ALGORITHMS, required=True)
    parser.add_argument("--train-seed", type=int, default=42,
                        help="use the model trained with this seed (default: 42)")
    parser.add_argument("--model", type=Path, default=None,
                        help="model file; overrides --train-seed, only with a single --algorithm")
    parser.add_argument("--hidden-size", type=int, default=64, help="DQN only, must match training")
    parser.add_argument("--density", nargs="+", choices=DENSITY_ORDER, default=["medium"])
    parser.add_argument("--route", nargs="+", choices=ROUTES, default=["straight"])
    parser.add_argument("--seed", type=int, nargs="+", default=[DEFAULT_TEST_SEED],
                        help="test seed(s), one video each (default: 1000)")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--fps", type=float, default=5.0, help="playback speed; 1 frame = 1 s")
    parser.add_argument("--hold", type=float, default=2.0, help="seconds to hold the last frame")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--zoom", type=float, default=800.0, help="SUMO-GUI zoom; larger = closer")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results" / "figures" / "policy_videos")
    args = parser.parse_args()

    if args.model is not None and len(args.algorithm) > 1:
        parser.error("--model 只能和一个 --algorithm 一起使用")
    if min(args.max_steps, args.fps, args.width, args.height, args.zoom) <= 0 or args.hold < 0:
        parser.error("--max-steps/--fps/--width/--height/--zoom 必须为正数，--hold 不能为负")

    # Check every model before opening SUMO-GUI.
    models = {a: args.model or model_path(a, args.train_seed) for a in args.algorithm}
    missing = [str(p) for p in models.values() if not Path(p).is_file()]
    if missing:
        parser.error("找不到模型：\n  " + "\n  ".join(missing) +
                     "\n请先训练，或用 --train-seed / --model 指定已有模型")

    train_label = f"model={args.model.name}" if args.model else f"train seed={args.train_seed}"
    tag = args.model.stem if args.model else f"train{args.train_seed}"
    summary = []
    for algorithm in args.algorithm:
        for density in args.density:
            for route in args.route:
                for seed in args.seed:
                    # A fresh agent per video keeps each result independent of the others.
                    agent = load_agent(algorithm, models[algorithm], args.hidden_size, seed)
                    output = (args.output_dir /
                              f"{algorithm}_{tag}_{density}_{route}_test{seed}.mp4").resolve()
                    print(f"\n===== recording {output.name} =====", flush=True)
                    record, frames = record_video(agent, algorithm, train_label, density, route,
                                                  seed, args, output)
                    summary.append((record, frames, output))

    print("\n" + "=" * 78)
    for record, frames, output in summary:
        print(f"{output}\n  outcome={record['outcome']}  reward={record['reward']:.2f}  "
              f"steps={record['steps']}  frames={frames}  "
              f"video={frames / args.fps + args.hold:.1f} s")
    print("=" * 78)


if __name__ == "__main__":
    main()
