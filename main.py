"""Demonstrate straight, left and right routes with observable signal control."""

import argparse
import os

if "SUMO_HOME" not in os.environ:
    try:
        import sumo
    except ImportError:
        pass
    else:
        os.environ["SUMO_HOME"] = sumo.SUMO_HOME

from baseline.rule_based import RuleBasedAgent
from environment.sumo_env import IntersectionEnv


def run_route(route, args, seed):
    env = IntersectionEnv(
        render_mode="human" if args.gui else None,
        traffic_density=args.density,
        ego_route=route,
        max_steps=args.max_steps,
        gui_delay_ms=args.gui_delay_ms,
        lane_change_control=args.lane_change,
        randomize_ego_spawn=args.random_spawn,
    )
    agent = RuleBasedAgent()
    waiting_steps = 0
    was_waiting = False
    previous_signal = None
    try:
        options = {"initial_signal_phase": 2} if args.start_red else None
        observation, info = env.reset(seed=seed, options=options)
        print(f"\n路线={route}  出口={info['exit_edge']}  "
              f"起点={info['ego_depart_position_m']:.1f}m  "
              f"起始车道={info['ego_depart_lane']}  初始相位={info['initial_phase_offset_s']}s")
        for step in range(args.max_steps):
            action = agent.select_action(observation, info)
            observation, reward, terminated, truncated, info = env.step(action)
            if info.get("lane_change_completed"):
                print(f"  第 {step + 1} 步：安全换道完成")
            signal = info["current_signal"]
            speed = info["speed_m_s"]
            waiting = signal == "red" and speed < 0.5 and not info["crossed_stop_line"]
            if waiting:
                waiting_steps += 1
            if waiting and not was_waiting:
                print(f"  第 {step + 1} 步：红灯前停车等待")
            if was_waiting and not waiting:
                print(f"  第 {step + 1} 步：结束等待，信号={signal}")
            if signal != previous_signal:
                print(f"  第 {step + 1} 步：信号={signal}，速度={speed:.1f} m/s")
            if step % 20 == 0 or terminated or truncated:
                print(
                    f"  第 {step + 1} 步：速度={speed:.1f} m/s，"
                    f"距停止线={info['remaining_distance_m']:.1f} m，动作={action}"
                )
            previous_signal = signal
            was_waiting = waiting
            if terminated or truncated:
                break
        success = bool(info.get("passed_intersection") and not (
            info.get("collision") or info.get("teleported") or info.get("red_light_violation")
        ))
        print(
            f"结果：{'通过路口' if success else '未成功通过'}；"
            f"红灯静止等待 {waiting_steps} 步；"
            f"碰撞={info.get('collision')}；闯红灯={info.get('red_light_violation')}"
        )
        return success
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description="SUMO 三路线与红灯等待演示")
    parser.add_argument("--gui", action="store_true", help="打开 SUMO-GUI")
    parser.add_argument(
        "--density", choices=["low", "medium", "high", "extreme"],
        default="medium", help="背景交通密度"
    )
    parser.add_argument(
        "--route", choices=["straight", "left", "right", "all"],
        default="straight", help="主车路线；all 依次演示三条路线"
    )
    parser.add_argument(
        "--start-red", action="store_true",
        help="从南北方向红灯相位开始，观察停车等待"
    )
    parser.add_argument("--seed", type=int, default=42, help="可复现的随机种子")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--gui-delay-ms", type=int, default=300)
    parser.add_argument("--random-spawn", action="store_true", help="随机选择合法起点；换道模式下也随机起始车道")
    parser.add_argument("--lane-change", action="store_true", help="启用纵向加速度与安全换道联合动作")
    args = parser.parse_args()

    routes = ("straight", "left", "right") if args.route == "all" else (args.route,)
    outcomes = [run_route(route, args, args.seed + index) for index, route in enumerate(routes)]
    if not all(outcomes):
        raise SystemExit("至少一条路线未成功通过；请查看上方的碰撞、红灯和信号记录。")


if __name__ == "__main__":
    main()
