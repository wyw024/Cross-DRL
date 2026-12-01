# # test_reward.py
# import time
# from environment.sumo_env import IntersectionEnv

# def choose_action(obs):
#     """简单规则控制，仅用于检查环境和奖励函数。"""
#     speed = float(obs[0]) * 13.89
#     distance = float(obs[1]) * 250.0
#     signal = float(obs[2])

#     # 红灯：根据车速逐渐减速
#     if signal < 0.25:
#         if speed > 5:
#             return 0       # -3 m/s²
#         elif speed > 1:
#             return 1       # -1 m/s²
#         return 2           # 保持停车

#     # 黄灯：谨慎减速
#     if signal < 0.75:
#         return 1 if speed > 2 else 2

#     # 绿灯：逐渐加速
#     if speed < 7:
#         return 4           # +2 m/s²
#     return 3               # +1 m/s²


# def main():
#     env = IntersectionEnv(
#         render_mode="human",
#         max_steps=300,
#         traffic_density="medium",
#         gui_delay_ms=300,
#         randomize_signal_phase=True,
#         ego_route="left"
#     )

#     try:
#         obs, info = env.reset(seed=42)
#         print("\n========== 环境初始化 ==========")
#         print("路线：", info["ego_route"])
#         print("交通密度：", info["traffic_density"])
#         print("SUMO seed：", info["sumo_seed"])
#         print("初始观测：", obs)

#         episode_reward = 0.0

#         while True:
#             action = choose_action(obs)
#             obs, reward, terminated, truncated, info = env.step(action)
#             episode_reward += reward

#             print(
#                 f"\nStep {info['step']:03d} | "
#                 f"Action={action} | "
#                 f"Speed={info['speed_m_s']:.2f} m/s | "
#                 f"Signal={info['current_signal']} | "
#                 f"Reward={reward:.3f}"
#             )

#             print(
#                 f"  Progress={info['reward_progress']:.3f} | "
#                 f"Time={info['reward_time']:.3f} | "
#                 f"Acceleration={info['reward_acceleration']:.3f} | "
#                 f"Jerk={info['reward_jerk']:.3f} | "
#                 f"Gap={info['reward_gap']:.3f} | "
#                 f"TTC={info['reward_ttc']:.3f} | "
#                 f"Terminal={info['reward_terminal']:.3f}"
#             )

#             if terminated or truncated:
#                 print("\n========== Episode 结束 ==========")
#                 print("累计奖励：", round(episode_reward, 3))
#                 print("结束原因：", {
#                     "passed": info["passed_intersection"],
#                     "collision": info["collision"],
#                     "red_light_violation": info["red_light_violation"],
#                     "teleported": info["teleported"],
#                     "truncated": truncated
#                 })
#                 break

#     finally:
#         input("\n按 Enter 关闭 SUMO-GUI...")
#         env.close()


# if __name__ == "__main__":
#     main()



from environment.sumo_env import IntersectionEnv

EGO_ID = "ego"
LEADER_ID = "safety_test_leader"
MAX_SPEED = 13.89
MAX_LEADER_DISTANCE = 100.0


def add_test_leader(env, initial_gap=35.0, leader_speed=6.0):
    """在主车同车道前方插入一辆可控测试前车。"""
    conn = env.connection

    if LEADER_ID in conn.vehicle.getIDList():
        conn.vehicle.remove(LEADER_ID)

    lane_id = conn.vehicle.getLaneID(EGO_ID)
    lane_index = conn.vehicle.getLaneIndex(EGO_ID)
    ego_pos = conn.vehicle.getLanePosition(EGO_ID)
    ego_length = conn.vehicle.getLength(EGO_ID)
    lane_length = conn.lane.getLength(lane_id)

    # SUMO 的 departPos 表示车辆在车道上的纵向插入位置
    leader_pos = ego_pos + initial_gap + ego_length

    if leader_pos >= lane_length - 10:
        raise RuntimeError(
            f"前车插入位置超出车道范围：{leader_pos:.2f} m"
        )

    conn.vehicle.add(
        vehID=LEADER_ID,
        routeID=env.route_id,
        typeID="car",
        depart="now",
        departLane=str(lane_index),
        departPos=str(leader_pos),
        departSpeed=str(leader_speed)
    )

    # 推进一步，让 SUMO 完成前车插入
    conn.simulationStep()

    if LEADER_ID not in conn.vehicle.getIDList():
        raise RuntimeError(
            "测试前车插入失败，请检查车道空间或 SUMO 插入条件。"
        )

    conn.vehicle.setLaneChangeMode(LEADER_ID, 0)
    conn.vehicle.setColor(LEADER_ID, (0, 100, 255, 255))

    # 同步环境内部状态，避免额外仿真步影响进度和加速度计算
    env.previous_speed = conn.vehicle.getSpeed(EGO_ID)
    env.previous_position = conn.vehicle.getPosition(EGO_ID)
    env.previous_distance = env._get_remaining_distance()
    env.previous_travel_distance = conn.vehicle.getDistance(EGO_ID)
    env.previous_acceleration = 0.0

    obs = env._observation()

    gap = conn.vehicle.getLeader(EGO_ID, MAX_LEADER_DISTANCE)

    print("\n========== 测试前车插入成功 ==========")
    print("前车 ID：", LEADER_ID)
    print("主车车道：", lane_id)
    print("前车初始速度：", conn.vehicle.getSpeed(LEADER_ID), "m/s")

    if gap is not None:
        print("实际初始车距：", round(gap[1], 2), "m")
    else:
        print("警告：暂未检测到前车")

    return obs


def choose_action(obs):
    """规则控制：逐渐接近前车，在安全距离不足时制动。"""
    speed = float(obs[0]) * MAX_SPEED
    signal = float(obs[2])

    gap = float(obs[3]) * MAX_LEADER_DISTANCE
    leader_speed = float(obs[4]) * MAX_SPEED
    leader_present = float(obs[6])

    # 红灯：优先停车
    if signal < 0.25:
        if speed > 5:
            return 0
        elif speed > 1:
            return 1
        return 2

    # 黄灯：谨慎减速
    if signal < 0.75:
        return 1 if speed > 2 else 2

    # 有前车时，根据安全距离控制
    if leader_present > 0.5:
        safe_gap = max(5.0, 2.0 + 1.5 * speed)
        closing_speed = speed - leader_speed

        # 进入安全距离以内，立即制动
        if gap < safe_gap:
            return 0

        # 接近安全距离时停止继续加速
        if gap < safe_gap + 5 and closing_speed > 0.5:
            return 2

    # 绿灯且前方距离充足：逐渐加速
    if speed < 7:
        return 4
    return 3


def main():
    env = IntersectionEnv(
        render_mode="human",
        max_steps=300,
        traffic_density="high",
        gui_delay_ms=300,
        randomize_signal_phase=False,
        ego_route="left"
    )

    try:
        obs, info = env.reset(seed=42)

        print("\n========== 环境初始化 ==========")
        print("路线：", info["ego_route"])
        print("交通密度：", info["traffic_density"])
        print("SUMO seed：", info["sumo_seed"])
        print("初始观测：", obs)

        # 插入人为设置的同车道前车
        obs = add_test_leader(
            env,
            initial_gap=35.0,
            leader_speed=6.0
        )

        episode_reward = 0.0
        gap_penalty_steps = 0
        ttc_penalty_steps = 0
        leader_detected_steps = 0

        while True:
            action = choose_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward

            speed = info["speed_m_s"]
            gap = info["leader_gap_m"]
            leader_speed = info["leader_speed_m_s"]
            leader_present = info["leader_present"]
            closing_speed = speed - leader_speed

            if leader_present:
                leader_detected_steps += 1
                safe_gap = max(5.0, 2.0 + 1.5 * speed)
                ttc = (
                    gap / closing_speed
                    if closing_speed > 0.1 else float("inf")
                )
            else:
                safe_gap = 0.0
                ttc = float("inf")

            if info["reward_gap"] < 0:
                gap_penalty_steps += 1

            if info["reward_ttc"] < 0:
                ttc_penalty_steps += 1

            print(
                f"\nStep {info['step']:03d} | "
                f"Action={action} | "
                f"Speed={speed:.2f} m/s | "
                f"Reward={reward:.3f}"
            )

            print(
                f"  Leader={leader_present} | "
                f"Gap={gap:.2f} m | "
                f"LeaderSpeed={leader_speed:.2f} m/s | "
                f"ClosingSpeed={closing_speed:.2f} m/s"
            )

            print(
                f"  SafeGap={safe_gap:.2f} m | "
                f"TTC={ttc:.2f} s"
            )

            print(
                f"  Progress={info['reward_progress']:.3f} | "
                f"Time={info['reward_time']:.3f} | "
                f"Acceleration={info['reward_acceleration']:.3f} | "
                f"Jerk={info['reward_jerk']:.3f} | "
                f"GapReward={info['reward_gap']:.3f} | "
                f"TTCReward={info['reward_ttc']:.3f} | "
                f"Terminal={info['reward_terminal']:.3f}"
            )

            if terminated or truncated:
                print("\n========== Episode 结束 ==========")
                print("累计奖励：", round(episode_reward, 3))
                print("结束原因：", {
                    "passed": info["passed_intersection"],
                    "collision": info["collision"],
                    "red_light_violation": info["red_light_violation"],
                    "teleported": info["teleported"],
                    "truncated": truncated
                })

                print("\n========== 前车安全惩罚统计 ==========")
                print("检测到前车的步数：", leader_detected_steps)
                print("Gap 惩罚触发次数：", gap_penalty_steps)
                print("TTC 惩罚触发次数：", ttc_penalty_steps)
                print("累计奖励：", round(episode_reward, 3))
                break

    finally:
        input("\n按 Enter 关闭 SUMO-GUI...")
        env.close()


if __name__ == "__main__":
    main()
