# -*- coding: utf-8 -*-
"""录制训练模型的 SUMO-GUI 演示视频（每段 20 秒：100 帧、5 fps，对应 100 秒连续仿真）。

模型贪心控制主车（无探索），信号灯不做任何干预。主车通过出口后由 SUMO 接管，继续展示交通；
视频不表示强化学习控制了完整 100 秒。每帧对应 1 个仿真步，5 fps 即 5 倍速播放。

在仓库根目录运行（需要 SUMO-GUI 和图形环境；服务器无显示器时用 xvfb-run 包一层）：
    python -m visualization.record_demo                                   # Q-learning，种子 42，中密度，三个出口
    python -m visualization.record_demo --algorithm dqn --train-seed 43
    python -m visualization.record_demo --algorithm double_dqn --train-seed 44 --route left --density high
    xvfb-run -a -s "-screen 0 1400x900x24" python -m visualization.record_demo

输出：demo_videos/<算法>_seed<训练种子>_<密度>_<出口>_test<测试种子>.mp4

默认加 --require-pass：先无界面试跑，从 --seed 起向后找到第一个主车成功通过的测试种子再录制，
因此默认视频展示的是成功案例，而不是完整测试集的表现；--no-require-pass 则固定使用 --seed。
额外依赖：pip install imageio imageio-ffmpeg pillow
"""

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "demo_videos"
NAMES = {"q_learning": "Q-learning", "dqn": "DQN", "double_dqn": "Double DQN"}
FRAMES, FPS, SIZE = 100, 5, (1280, 720)


def find_font(explicit=None):
    candidates = [explicit, os.environ.get("CROSS_DRL_FONT"), "C:/Windows/Fonts/arial.ttf",
                  "/System/Library/Fonts/Supplemental/Arial.ttf",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for path in candidates:
        if path and Path(path).is_file():
            return path
    raise FileNotFoundError("找不到字体文件，请用 --font 指定一个 .ttf 文件")


def model_path(algorithm, train_seed, final_model):
    if algorithm == "q_learning":
        folder = ROOT / "models" / "q_learning" / f"seed_{train_seed}"
        best = folder / "best_val_q_table.npz"
        return folder / "q_table.npz" if final_model or not best.exists() else best
    folder = ROOT / "results" / algorithm / f"seed_{train_seed}"
    best = folder / "best_checkpoint.pt"
    return folder / "checkpoint.pt" if final_model or not best.exists() else best


def load_agent(algorithm, path, seed):
    if algorithm == "q_learning":
        from algorithms.q_learning import QLearningAgent
        agent = QLearningAgent(seed=seed)       # 种子只用于打破 Q 值并列
        agent.load(path)
        agent.epsilon = 0.0
        return agent
    from algorithms.double_dqn import DoubleDQNAgent
    from algorithms.dqn import DQNAgent
    agent = (DQNAgent if algorithm == "dqn" else DoubleDQNAgent)(seed=seed)
    agent.load(path)
    return agent


def dry_run_passes(algorithm, path, density, route, seed, max_steps):
    """无界面试跑一回合，返回主车是否安全通过。"""
    from environment.sumo_env import IntersectionEnv
    env = IntersectionEnv(max_steps=max_steps, traffic_density=density, ego_route=route)
    try:
        agent = load_agent(algorithm, path, seed)
        obs, info = env.reset(seed=seed, options={"density": density, "ego_route": route})
        while True:
            obs, _, terminated, truncated, info = env.step(
                int(agent.select_action(obs, info, training=False)))
            if terminated or truncated:
                return bool(info.get("passed_intersection")) and not info.get("collision") \
                    and info.get("red_light_violation") is not True and not info.get("teleported")
    finally:
        env.close()


def wait_for_image(path, timeout=10.0):
    end, previous = time.time() + timeout, 0
    while time.time() < end:
        size = path.stat().st_size if path.exists() else 0
        if size and size == previous:
            return
        previous = size
        time.sleep(0.03)
    raise RuntimeError(f"截图未生成：{path}")


def record(args, algorithm, route, seed, path):
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from environment.sumo_env import IntersectionEnv

    VIDEO_DIR.mkdir(exist_ok=True)
    name = f"{algorithm}_seed{args.train_seed}_{args.density}_{route}_test{seed}.mp4"
    target = VIDEO_DIR / name
    font = ImageFont.truetype(find_font(args.font), 21)
    agent = load_agent(algorithm, path, seed)
    env = IntersectionEnv(render_mode="human", max_steps=args.max_steps, traffic_density=args.density,
                          gui_delay_ms=0, gui_quit_on_end=True, ego_route=route)
    done, passed_at, camera_reset, writer = False, None, False, None
    outcome = "running"
    tmp = Path(tempfile.mkdtemp(prefix="demo_"))
    try:
        observation, info = env.reset(seed=seed, options={"density": args.density, "ego_route": route})
        conn = env.connection
        view = conn.gui.getIDList()[0]
        conn.gui.setSchema(view, "real world")
        conn.gui.trackVehicle(view, "ego")
        conn.gui.setZoom(view, 800)
        writer = imageio.get_writer(str(tmp / "video.mp4"), fps=FPS, codec="libx264", quality=8,
                                    macro_block_size=16)
        for step in range(1, FRAMES + 1):
            if done and not camera_reset and "ego" not in conn.vehicle.getIDList():
                conn.gui.trackVehicle(view, "")          # 主车离开后切换到全局视角
                bounds = conn.simulation.getNetBoundary()
                conn.gui.setOffset(view, (bounds[0][0] + bounds[1][0]) / 2, (bounds[0][1] + bounds[1][1]) / 2)
                conn.gui.setZoom(view, 200)
                camera_reset = True
            frame_path = tmp / f"frame_{step:03}.png"
            conn.gui.screenshot(view, str(frame_path), width=SIZE[0], height=SIZE[1])
            if not done:
                action = int(agent.select_action(observation, info, training=False))
                observation, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    done, passed_at = True, step
                    outcome = ("passed" if info.get("passed_intersection") else
                               "missed_lane" if info.get("missed_lane") else "failed")
                    if "ego" in conn.vehicle.getIDList():
                        conn.vehicle.setSpeed("ego", -1)  # 交还 SUMO 控制
            else:
                conn.simulationStep()
            wait_for_image(frame_path)
            with Image.open(frame_path) as raw:
                frame = raw.convert("RGB").resize(SIZE)
            draw = ImageDraw.Draw(frame, "RGBA")
            status = (f"{NAMES[algorithm]}: approaching / crossing" if not done else
                      "Task passed: continuing traffic simulation" if outcome == "passed" else
                      f"Episode ended ({outcome}): continuing traffic simulation")
            lines = [f"{NAMES[algorithm]} | training seed {args.train_seed} | test seed {seed}",
                     f"Exit: {route} | {args.density.capitalize()} traffic | Simulation: {step} s", status]
            draw.rounded_rectangle((14, 14, 1010, 122), radius=10, fill=(0, 0, 0, 185))
            for i, line in enumerate(lines):
                draw.text((28, 23 + i * 30), line, font=font, fill="white")
            writer.append_data(np.asarray(frame))
        writer.close()
        writer = None
    finally:
        if writer is not None:
            writer.close()
        env.close()
    shutil.copy2(tmp / "video.mp4", target)
    shutil.rmtree(tmp, ignore_errors=True)
    result = {"video": str(target.relative_to(ROOT)), "algorithm": algorithm, "route": route,
              "test_seed": seed, "frames": FRAMES, "fps": FPS, "ego_finished_at_s": passed_at,
              "outcome": outcome}
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algorithm", choices=list(NAMES), default="q_learning")
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--density", choices=("low", "medium", "high"), default="medium")
    parser.add_argument("--route", choices=("straight", "left", "right", "all"), default="all")
    parser.add_argument("--seed", type=int, default=3000, help="首个测试种子")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--final-model", action="store_true", help="使用最后一回合模型而不是验证最优模型")
    parser.add_argument("--require-pass", action=argparse.BooleanOptionalAction, default=True,
                        help="先试跑并选用第一个主车成功通过的测试种子（默认开启）")
    parser.add_argument("--search-limit", type=int, default=50, help="--require-pass 最多向后尝试的种子数")
    parser.add_argument("--font", default=None, help="水印字体 .ttf 路径")
    args = parser.parse_args()

    path = model_path(args.algorithm, args.train_seed, args.final_model)
    if not path.exists():
        raise SystemExit(f"找不到模型：{path}\n请先训练，见 README")
    routes = ("straight", "left", "right") if args.route == "all" else (args.route,)
    results = []
    for route in routes:
        seed = args.seed
        if args.require_pass:
            for seed in range(args.seed, args.seed + args.search_limit):
                if dry_run_passes(args.algorithm, path, args.density, route, seed, args.max_steps):
                    break
            else:
                raise SystemExit(f"{route}：{args.search_limit} 个种子内没有成功回合，请加 --no-require-pass")
        results.append(record(args, args.algorithm, route, seed, path))
    VIDEO_DIR.mkdir(exist_ok=True)
    (VIDEO_DIR / f"{args.algorithm}_seed{args.train_seed}_{args.density}_metadata.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
