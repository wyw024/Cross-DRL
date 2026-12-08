
# -*- coding: utf-8 -*-
"""
SUMO Reinforcement Learning Environment
---------------------------------------
四岔路口自动驾驶车辆纵向控制环境。
功能：
1. 基于 Gymnasium 封装 SUMO / TraCI
2. 五种纵向加速度动作
3. 七维连续状态观测
4. 支持 low / medium / high 三种交通密度，以及 extreme（2.0 倍）压力测试密度
5. reset 时随机化初始交通信号灯相位
6. 区分主车和背景交通车辆
7. 检测碰撞、传送、闯红灯和通过路口
8. 提供用于 Q-learning / DQN 的统一接口
状态空间：
0. speed              当前速度 / 最高速度
1. remaining_distance 剩余距离 / 250m
2. signal              红灯=0，黄灯=0.5，绿灯=1
3. gap                 前车距离 / 100m
4. leader_speed        前车速度 / 最高速度
5. relative_speed      相对速度 / 最高速度
6. leader_present       是否存在同车道前车
动作空间：
0: -3.0 m/s²
1: -1.0 m/s²
2:  0.0 m/s²
3: +1.0 m/s²
4: +2.0 m/s²
注意：
- 仿真步长默认为 1 秒。
- 主车从 north_in 进入，可预设直行、左转或右转；动作仍控制纵向加速度。
- 信号灯 TLS ID 默认为 junction。
"""
import os
import sys
import math
import random
import subprocess
import xml.etree.ElementTree as ET
import gymnasium as gym
import numpy as np
from gymnasium import spaces

# ============================================================
# 1. SUMO / TraCI 环境配置
# ============================================================
if "SUMO_HOME" not in os.environ:
    raise EnvironmentError(
        "未检测到 SUMO_HOME 环境变量，请先配置 SUMO 环境。"
    )
SUMO_HOME = os.environ["SUMO_HOME"]
TOOLS = os.path.join(SUMO_HOME, "tools")
if TOOLS not in sys.path:
    sys.path.append(TOOLS)
import traci
import sumolib

# ============================================================
# 2. 全局参数
# ============================================================
# SUMO 配置文件
SUMO_CONFIG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "network",
    "intersection.sumocfg"
)
# 交通信号灯 ID
TLS_ID = "junction"
# 主车 ID
EGO_ID = "ego"
# 主车路线 ID 与目标出口（从北侧驶入）
EGO_ROUTES = {
    "straight": ("n_s", "south_out"),
    "left": ("n_e", "east_out"),
    "right": ("n_w", "west_out"),
}
# 主车车辆类型
EGO_TYPE_ID = "car"
# 仿真步长
STEP_LENGTH = 1.0
# 最大速度
MAX_SPEED = 13.89
# 路口前最大观测距离
MAX_REMAINING_DISTANCE = 250.0
# 前车观测距离
MAX_LEADER_DISTANCE = 100.0
# episode 最大步数
DEFAULT_MAX_STEPS = 300
# 交通密度对应的 SUMO scale
# extreme（2.0 倍）是压力测试档：默认的 "all" 评估和 "mixed" 训练不包含它，
# 需要时显式指定 --density extreme / all+extreme。
DENSITY_SCALE = {
    "low": 0.5,
    "medium": 1.0,
    "high": 1.5,
    "extreme": 2.0
}
# 五种动作对应的加速度
ACTION_ACCELERATIONS = {
    0: -3.0,
    1: -1.0,
    2: 0.0,
    3: 1.0,
    4: 2.0
}
# ---- 换道任务参数 ----
LANE_DEADLINE_M = 30.0          # 距停止线不足该距离时禁止换道
LANE_POTENTIAL = 3.0            # 位于目标车道的势能
LANE_GAMMA = 0.99               # 必须与训练使用的折扣因子一致
LANE_COOLDOWN_STEPS = 3         # 换道完成后的冷却步数
MISSED_LANE_PENALTY = 50.0      # 到换道截止点仍在错误车道
TIMEOUT_PENALTY = 30.0          # 回合超时
STALL_PENALTY = 0.2             # 无正当理由停车且未请求加速
STALL_SPEED_M_S = 0.5
STALL_QUEUE_GAP_M = 10.0
STALL_STOPLINE_M = 15.0
TARGET_LANE = {"left": 1, "right": 0}     # 直行两条车道均可

# 信号灯相位持续时间
# 必须与 network.net.xml 中的 tlLogic 一致
SIGNAL_PHASE_DURATIONS = [42, 3, 42, 3]
SIGNAL_CYCLE_LENGTH = sum(SIGNAL_PHASE_DURATIONS)
# 信号灯相位类型
# 0: 南北绿灯
# 1: 南北黄灯
# 2: 东西绿灯
# 3: 东西黄灯

# ============================================================
# 3. Gymnasium 环境
# ============================================================
class IntersectionEnv(gym.Env):
    metadata = {
        "render_modes": ["human"],
        "render_fps": 1
    }

    def __init__(
        self,
        render_mode=None,
        max_steps=DEFAULT_MAX_STEPS,
        traffic_density="medium",
        gui_delay_ms=500,
        gui_quit_on_end=False,
        randomize_signal_phase=True,
        ego_route="straight",
    ):
        super().__init__()
        # ----------------------------------------------------
        # 基本参数
        # ----------------------------------------------------
        self.render_mode = render_mode
        self.max_steps = int(max_steps)
        self.traffic_density = traffic_density
        if ego_route not in EGO_ROUTES:
            raise ValueError(f"ego_route 必须是 {list(EGO_ROUTES)}")
        self.default_ego_route = ego_route
        self.ego_route = ego_route
        self.route_id, self.exit_edge = EGO_ROUTES[ego_route]
        self.gui_delay_ms = int(gui_delay_ms)
        self.gui_quit_on_end = bool(gui_quit_on_end)
        self.randomize_signal_phase = bool(randomize_signal_phase)
        self.lane_cooldown = 0
        self.lane_potential = 0.0
        if traffic_density not in DENSITY_SCALE:
            raise ValueError(
                f"traffic_density 必须是 {list(DENSITY_SCALE.keys())}"
            )
        if self.max_steps <= 0:
            raise ValueError("max_steps 必须大于 0")
        if not os.path.exists(SUMO_CONFIG):
            raise FileNotFoundError(
                f"找不到 SUMO 配置文件：{SUMO_CONFIG}"
            )
        # ----------------------------------------------------
        # 动作空间
        # ----------------------------------------------------
        self.action_space = spaces.Discrete(15)
        # ----------------------------------------------------
        # 状态空间
        # ----------------------------------------------------
        # 7 维车辆/信号状态 + 目标出口 one-hot、当前车道、左右换道安全标志
        # + 需要换道方向、距换道截止点余量、当前相位剩余时间，共 16 维
        low = [0, 0, 0, 0, 0, -1, 0] + [0] * 6 + [-1, 0, 0]
        high = [1, 1, 1, 1, 1, 1, 1] + [1] * 6 + [1, 1, 1]
        self.observation_space = spaces.Box(
            low=np.array(low, dtype=np.float32),
            high=np.array(high, dtype=np.float32),
            dtype=np.float32
        )
        self.observation_dim = self.observation_space.shape[0]
        # ----------------------------------------------------
        # 仿真状态
        # ----------------------------------------------------
        self.connection = None
        self.step_count = 0
        self.episode_reward = 0.0
        self.ego_departed = False
        self.ego_arrived = False
        self.ego_passed_intersection = False
        self.ego_collision = False
        self.ego_teleported = False
        self.red_light_violation = False
        self.signal_boundary_uncertain = False
        self.has_entered_junction = False
        self.initial_phase_offset_s = None
        self.insertion_delay_steps = 0
        self.previous_speed = None
        self.previous_position = None
        self.previous_distance = None
        self.previous_acceleration = 0.0
        self.previous_travel_distance = 0.0
        self.ego_depart_position_m = 0.0
        self.ego_depart_lane = "best"

        # ----------------------------------------------------
        # 背景交通统计
        # ----------------------------------------------------
        self.total_background_departed = 0
        self.total_background_arrived = 0
        self.background_vehicle_count = 0
        # ----------------------------------------------------
        # 信号灯越线信息
        # ----------------------------------------------------
        self.signal_before_crossing = None
        self.signal_after_crossing = None
        self.crossing_signal_uncertain = False
        self.crossing_red_violation = False
        # ----------------------------------------------------
        # 路口状态
        # ----------------------------------------------------
        self.current_signal = None
        self.current_leader_gap = None
        self.current_leader_speed = None
        # ----------------------------------------------------
        # SUMO 启动命令
        # ----------------------------------------------------
        self.sumo_binary = sumolib.checkBinary(
            "sumo-gui" if render_mode == "human" else "sumo"
        )

    # ========================================================
    # 4. SUMO 启动与关闭
    # ========================================================
    def _start_sumo(self, sumo_seed):
        if self.connection is not None:
            self._close_sumo()
        command = [
            self.sumo_binary,
            "-c", SUMO_CONFIG,
            "--step-length", str(STEP_LENGTH),
            "--seed", str(sumo_seed),
            "--scale",
            str(DENSITY_SCALE[self.traffic_density]),
            "--no-step-log", "true",
            "--duration-log.disable", "true",
            "--collision.action", "warn",
            "--time-to-teleport", "300"
        ]
        if self.render_mode == "human":
            command.extend([
                "--start",
                "--quit-on-end",
                "true" if self.gui_quit_on_end else "false",
                "--delay",
                str(self.gui_delay_ms)
            ])
        else:
            command.extend(["--no-warnings", "true"])
        traci.start(command, label="intersection_env")
        self.connection = traci.getConnection("intersection_env")

    def _close_sumo(self):
        if self.connection is not None:
            try:
                self.connection.close()
            except Exception:
                pass
            self.connection = None

    # ========================================================
    # 5. 信号灯状态
    # ========================================================
    @staticmethod
    def _signal_class(signal_char):
        """
        将 SUMO 信号灯字符映射为统一类别。
        G / g -> green
        y     -> yellow
        r     -> red
        其他  -> unknown
        """
        if signal_char in ("G", "g"):
            return "green"
        elif signal_char == "y":
            return "yellow"
        elif signal_char == "r":
            return "red"
        return "unknown"

    def _get_tls_state(self, tls_id=TLS_ID):
        """
        获取当前信号灯状态字符串。
        """
        if self.connection is None:
            return None
        try:
            state = self.connection.trafficlight.getRedYellowGreenState(tls_id)
            return state
        except traci.TraCIException:
            return None

    def _get_signal_for_ego(self):
        """
        获取主车当前车道对应的信号灯状态。
        getNextTLS() 返回：
        (tlsID, tlsIndex, distance, state)
        """
        if self.connection is None:
            return None, None, None
        try:
            next_tls = self.connection.vehicle.getNextTLS(EGO_ID)
            if not next_tls:
                return None, None, None
            tls_id, link_index, distance, state = next_tls[0]
            return tls_id, int(link_index), state
        except traci.TraCIException:
            return None, None, None

    def _get_signal_value(self):
        """
        获取用于 observation 的信号灯数值。
        red    = 0
        yellow = 0.5
        green  = 1
        no TLS = 1
        """
        tls_id, link_index, state = self._get_signal_for_ego()
        if tls_id is None:
            self.current_signal = None
            return 1.0
        signal_class = self._signal_class(state)
        if signal_class == "red":
            self.current_signal = "red"
            return 0.0
        elif signal_class == "yellow":
            self.current_signal = "yellow"
            return 0.5
        elif signal_class == "green":
            self.current_signal = "green"
            return 1.0
        self.current_signal = "unknown"
        return 0.5

    # ========================================================
    # 6. 随机化初始信号灯相位
    # ========================================================
    def _randomize_initial_signal_phase(self, initial_phase=None):
        """
        随机化信号灯初始相位。
        不通过推进 SUMO 仿真来实现随机化，
        而是直接设置 TLS 当前 phase 和剩余持续时间。
        这样不会在 episode 开始前额外生成背景车辆。
        """
        if initial_phase is None and not self.randomize_signal_phase:
            self.initial_phase_offset_s = 0
            return
        try:
            if initial_phase is not None:
                if not isinstance(initial_phase, int) or not 0 <= initial_phase < len(SIGNAL_PHASE_DURATIONS):
                    raise ValueError(f"initial_signal_phase 必须是 0 到 {len(SIGNAL_PHASE_DURATIONS) - 1} 的整数")
                offset = sum(SIGNAL_PHASE_DURATIONS[:initial_phase])
            else:
                offset = int(self.np_random.integers(0, SIGNAL_CYCLE_LENGTH))
            self.initial_phase_offset_s = offset
            elapsed = offset
            phase_index = 0
            remaining_duration = None
            for index, duration in enumerate(SIGNAL_PHASE_DURATIONS):
                if elapsed < duration:
                    phase_index = index
                    remaining_duration = duration - elapsed
                    break
                elapsed -= duration
            if remaining_duration is None:
                phase_index = 0
                remaining_duration = SIGNAL_PHASE_DURATIONS[0]
            self.connection.trafficlight.setPhase(TLS_ID, phase_index)
            self.connection.trafficlight.setPhaseDuration(TLS_ID, float(remaining_duration))
        except traci.TraCIException as error:
            raise RuntimeError(
                "随机化信号灯相位失败。"
                "请检查 TLS_ID 和 network.net.xml 中的相位配置。"
            ) from error

    # ========================================================
    # 7. 背景车辆统计
    # ========================================================
    def _update_traffic_counters(self):
        """
        累计统计背景车辆进入和离开数量。
        主车 ego 不计入背景车辆。
        """
        if self.connection is None:
            return
        try:
            departed_ids = self.connection.simulation.getDepartedIDList()
            arrived_ids = self.connection.simulation.getArrivedIDList()
            self.total_background_departed += sum(
                1 for vehicle_id in departed_ids if vehicle_id != EGO_ID
            )
            self.total_background_arrived += sum(
                1 for vehicle_id in arrived_ids if vehicle_id != EGO_ID
            )
            current_ids = self.connection.vehicle.getIDList()
            self.background_vehicle_count = sum(
                1 for vehicle_id in current_ids if vehicle_id != EGO_ID
            )
        except traci.TraCIException:
            pass

    def _get_background_vehicle_count(self):
        """
        获取当前背景车辆数量。
        """
        if self.connection is None:
            return 0
        try:
            vehicle_ids = self.connection.vehicle.getIDList()
            return sum(1 for vehicle_id in vehicle_ids if vehicle_id != EGO_ID)
        except traci.TraCIException:
            return 0

    # ========================================================
    # 8. 车辆道路信息
    # ========================================================
    def _get_ego_road_id(self):
        try:
            return self.connection.vehicle.getRoadID(EGO_ID)
        except traci.TraCIException:
            return None

    def _get_ego_lane_id(self):
        try:
            return self.connection.vehicle.getLaneID(EGO_ID)
        except traci.TraCIException:
            return None

    def _get_remaining_distance(self):
        """
        获取主车到停止线的剩余距离。
        主车从 north_in 进入，目标出口由 ego_route 决定。
        """
        try:
            road_id = self._get_ego_road_id()
            lane_id = self._get_ego_lane_id()
            if road_id is None:
                return MAX_REMAINING_DISTANCE
            if road_id.startswith(":"):
                return 0.0
            if road_id == "north_in":
                lane_position = self.connection.vehicle.getLanePosition(EGO_ID)
                lane_length = self.connection.lane.getLength(lane_id)
                remaining = lane_length - lane_position
                return float(np.clip(remaining, 0, MAX_REMAINING_DISTANCE))
            if road_id == self.exit_edge:
                return 0.0
            return MAX_REMAINING_DISTANCE
        except traci.TraCIException:
            return MAX_REMAINING_DISTANCE

    # ========================================================
    # 9. 前车信息
    # ========================================================
    def _get_leader_info(self):
        """
        获取同车道前车信息。
        返回：
        gap         前车距离
        leader_speed 前车速度
        """
        try:
            leader = self.connection.vehicle.getLeader(EGO_ID, MAX_LEADER_DISTANCE)
            if leader is None:
                self.current_leader_gap = None
                self.current_leader_speed = None
                return MAX_LEADER_DISTANCE, 0.0, 0.0
            leader_id, gap = leader
            leader_speed = self.connection.vehicle.getSpeed(leader_id)
            self.current_leader_gap = float(gap)
            self.current_leader_speed = float(leader_speed)
            return float(gap), float(leader_speed), 1.0
        except traci.TraCIException:
            self.current_leader_gap = None
            self.current_leader_speed = None
            return MAX_LEADER_DISTANCE, 0.0, 0.0

    # ========================================================
    # 10. 状态观测
    # ========================================================
    def _safe_adjacent_lane(self, direction):
        """检查同一路段相邻车道的前后间距；SUMO 再作最终安全检查。"""
        if self._get_ego_road_id() != "north_in" or self._get_remaining_distance() < LANE_DEADLINE_M:
            return False
        lane_index = self.connection.vehicle.getLaneIndex(EGO_ID)
        target_index = lane_index + direction
        if not 0 <= target_index < self.connection.edge.getLaneNumber("north_in"):
            return False
        target_lane = f"north_in_{target_index}"
        ego_position = self.connection.vehicle.getLanePosition(EGO_ID)
        ego_speed = self.connection.vehicle.getSpeed(EGO_ID)
        for vehicle_id in self.connection.lane.getLastStepVehicleIDs(target_lane):
            if vehicle_id == EGO_ID:
                continue
            gap = self.connection.vehicle.getLanePosition(vehicle_id) - ego_position
            if gap >= 0 and gap < max(10.0, ego_speed * 1.5):
                return False
            if gap < 0 and -gap < max(10.0, self.connection.vehicle.getSpeed(vehicle_id) * 1.5):
                return False
        return True

    def _action_mask(self):
        """合法动作掩码（长度 15）。"""
        mask = np.zeros(15, dtype=bool)
        mask[0:5] = True
        if self.lane_cooldown == 0 and EGO_ID in self.connection.vehicle.getIDList():
            mask[5:10] = self._safe_adjacent_lane(1)
            mask[10:15] = self._safe_adjacent_lane(-1)
        return mask

    def _current_lane_potential(self):
        """仅在 north_in 上更新；进入路口后保持原值。"""
        target = TARGET_LANE.get(self.ego_route)
        if target is None:
            return 0.0
        if self._get_ego_road_id() != "north_in":
            return self.lane_potential
        return LANE_POTENTIAL if self.connection.vehicle.getLaneIndex(EGO_ID) == target else 0.0

    def _lane_features(self):
        target = TARGET_LANE.get(self.ego_route)
        on_entry = self._get_ego_road_id() == "north_in"
        need, slack = 0.0, 0.0
        if on_entry:
            if target is not None:
                need = float(np.sign(target - self.connection.vehicle.getLaneIndex(EGO_ID)))
            slack = float(np.clip((self._get_remaining_distance() - LANE_DEADLINE_M) / 200.0, 0, 1))
        switch_in = (self.connection.trafficlight.getNextSwitch(TLS_ID)
                     - self.connection.simulation.getTime())
        return [need, slack, float(np.clip(switch_in / max(SIGNAL_PHASE_DURATIONS), 0, 1))]

    def _observation(self):
        """
        构建 observation：旧模式七维，换道模式十三维。
        顺序必须与 state_discretizer.py 保持一致。
        """
        if EGO_ID not in self.connection.vehicle.getIDList():
            return np.zeros(self.observation_dim, dtype=np.float32)
        # 当前速度
        speed = self.connection.vehicle.getSpeed(EGO_ID)
        # 剩余距离
        remaining = self._get_remaining_distance()
        # 信号灯
        signal = self._get_signal_value()
        # 前车信息
        gap, leader_speed, leader_present = self._get_leader_info()
        # 相对速度
        relative_speed = speed - leader_speed if leader_present > 0 else 0.0
        # 归一化
        observation = np.array(
            [
                speed / MAX_SPEED,
                remaining / MAX_REMAINING_DISTANCE,
                signal,
                gap / MAX_LEADER_DISTANCE,
                leader_speed / MAX_SPEED,
                relative_speed / MAX_SPEED,
                leader_present
            ],
            dtype=np.float32
        )
        # 限制范围
        observation[0] = np.clip(observation[0], 0, 1)
        observation[1] = np.clip(observation[1], 0, 1)
        observation[2] = np.clip(observation[2], 0, 1)
        observation[3] = np.clip(observation[3], 0, 1)
        observation[4] = np.clip(observation[4], 0, 1)
        observation[5] = np.clip(observation[5], -1, 1)
        observation[6] = np.clip(observation[6], 0, 1)
        goal = [float(self.ego_route == route) for route in ("straight", "left", "right")]
        lane_index = self.connection.vehicle.getLaneIndex(EGO_ID)
        lane_value = float(lane_index == 1) if self._get_ego_road_id() == "north_in" else 0.0
        mask = self._action_mask()          # 安全标志同时反映换道冷却
        flags = [float(mask[5]), float(mask[10])]
        observation = np.concatenate((observation, np.array(
            goal + [lane_value] + flags, dtype=np.float32
        )))
        observation = np.concatenate((observation, np.array(
            self._lane_features(), dtype=np.float32)))
        return observation

    # ========================================================
    # 11. 越线检测
    # ========================================================
    def _check_crossing(self, before_road, after_road):
        """
        检查主车是否从 north_in 越过停止线。
        仅在 crossing 发生的当前 step 检查信号灯状态。
        """
        self.crossing_signal_uncertain = False
        self.crossing_red_violation = False
        self.signal_before_crossing = None
        self.signal_after_crossing = None
        if before_road is None or after_road is None:
            return False
        crossing = (
            before_road == "north_in"
            and (
                after_road.startswith(":")
                or after_road == self.exit_edge
            )
        )
        if not crossing:
            return False
        self.has_entered_junction = True
        # 获取越线前信号灯
        before_tls = self._get_signal_for_ego()
        # 注意：调用此函数时主车已经执行 simulationStep，
        # 因此 getNextTLS 读取的是越线后的状态。
        #
        # 越线前状态由 step() 在 simulationStep 前缓存，
        # 这里使用缓存值进行判断。
        before_state = getattr(self, "_cached_signal_before_step", None)
        # 修补：越线后 getNextTLS 已无后续信号灯，改为按缓存的 (tls, link) 直接读取该灯当前字符。
        after_state = None
        link = getattr(self, "_cached_tls_link", None)
        if link is not None:
            try:
                after_state = self.connection.trafficlight.getRedYellowGreenState(link[0])[link[1]]
            except traci.TraCIException:
                after_state = None
        self.signal_before_crossing = before_state
        self.signal_after_crossing = after_state
        before_class = self._signal_class(before_state) if before_state is not None else "unknown"
        after_class = self._signal_class(after_state) if after_state is not None else "unknown"
        # 修补：越线前后均为红灯才判定闯红灯；该步内由红变绿属于边界情形，只记为不确定。
        if before_class == "red" and after_class == "red":
            self.crossing_red_violation = True
            self.red_light_violation = True
        elif before_class == "unknown" or (before_class == "red" and after_class != "red"):
            self.crossing_signal_uncertain = True
            self.signal_boundary_uncertain = True
        return True

    # ========================================================
    # 12. reset
    # ========================================================
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        route = options.get("ego_route", self.default_ego_route)
        if route not in EGO_ROUTES:
            raise ValueError(f"ego_route 必须是 {list(EGO_ROUTES)}")
        initial_phase = options.get("initial_signal_phase")
        if initial_phase is not None and (
            isinstance(initial_phase, bool)
            or not isinstance(initial_phase, int)
            or not 0 <= initial_phase < len(SIGNAL_PHASE_DURATIONS)
        ):
            raise ValueError(f"initial_signal_phase 必须是 0 到 {len(SIGNAL_PHASE_DURATIONS) - 1} 的整数")
        self.ego_route = route
        self.route_id, self.exit_edge = EGO_ROUTES[route]
        # ----------------------------------------------------
        # 更新交通密度
        # ----------------------------------------------------
        density = options.get("density", self.traffic_density)
        if density not in DENSITY_SCALE:
            raise ValueError(
                f"density 必须是 {list(DENSITY_SCALE.keys())}"
            )
        self.traffic_density = density
        # ----------------------------------------------------
        # 重置 episode 统计
        # ----------------------------------------------------
        self.step_count = 0
        self.episode_reward = 0.0
        self.ego_departed = False
        self.ego_arrived = False
        self.ego_passed_intersection = False
        self.ego_collision = False
        self.ego_teleported = False
        self.red_light_violation = False
        self.signal_boundary_uncertain = False
        self.has_entered_junction = False
        self.initial_phase_offset_s = None
        self.insertion_delay_steps = 0
        self.previous_speed = None
        self.previous_position = None
        self.previous_distance = None
        self.previous_acceleration = 0.0
        self.previous_travel_distance = 0.0
        self.total_background_departed = 0
        self.total_background_arrived = 0
        self.background_vehicle_count = 0
        self.signal_before_crossing = None
        self.signal_after_crossing = None
        self.crossing_signal_uncertain = False
        self.crossing_red_violation = False
        self._cached_signal_before_step = None
        # ----------------------------------------------------
        # 启动 SUMO
        # ----------------------------------------------------
        # 每次回合从 Gymnasium 随机生成器产生 SUMO 种子：显式 seed 可复现，
        # reset(seed=None) 延续随机序列，避免每回合重复同一背景车流。
        self.sumo_seed = int(self.np_random.integers(0, 2**31 - 1))
        self._start_sumo(self.sumo_seed)
        # ----------------------------------------------------
        # 随机初始信号灯相位
        # ----------------------------------------------------
        self._randomize_initial_signal_phase(initial_phase)
        # ----------------------------------------------------
        # 插入主车：检查路线并添加
        # ----------------------------------------------------
        # 获取当前 SUMO 已加载的路线 ID
        existing_routes = set(self.connection.route.getIDList())
        # 获取当前路网中的道路 ID
        existing_edges = set(self.connection.edge.getIDList())
        # 检查主车所需道路是否存在
        required_edges = ["north_in", self.exit_edge]
        missing_edges = [
            edge for edge in required_edges if edge not in existing_edges
        ]
        if missing_edges:
            self._close_sumo()
            raise RuntimeError(
                f"主车路线包含不存在的道路：{missing_edges}"
            )
        # 如果路线不存在，才动态添加
        if self.route_id not in existing_routes:
            try:
                self.connection.route.add(self.route_id, required_edges)
                print(f"[SUMO INFO] 成功创建主车路线：{self.route_id}")
            except traci.TraCIException as error:
                self._close_sumo()
                raise RuntimeError(
                    f"创建主车路线失败：{self.route_id}。"
                    f"请检查 north_in 和 {self.exit_edge} 是否连通。"
                ) from error
        else:
            print(f"[SUMO INFO] 使用已有主车路线：{self.route_id}")
        # 插入主车
        try:
            self.ego_depart_position_m = float(self.np_random.uniform(20.0, 80.0))
            self.ego_depart_lane = str(int(self.np_random.integers(0, 2)))
            self.connection.vehicle.add(
                vehID=EGO_ID,
                routeID=self.route_id,
                typeID=EGO_TYPE_ID,
                depart="now",
                departLane=self.ego_depart_lane,
                departPos=str(self.ego_depart_position_m),
                departSpeed="0"
            )
            # 禁止自主换道，TraCI 换道请求仍由 SUMO 检查安全间距。
            self.connection.vehicle.setLaneChangeMode(EGO_ID, 512)
        except traci.TraCIException as error:
            self._close_sumo()
            raise RuntimeError(
                f"主车插入失败："
                f"vehicle={EGO_ID}, "
                f"route={self.route_id}, "
                f"type={EGO_TYPE_ID}"
            ) from error
        # ----------------------------------------------------
        # 等待主车进入路网
        # ----------------------------------------------------
        ego_found = False
        for wait_step in range(60):
            self.connection.simulationStep()
            self._update_traffic_counters()
            vehicle_ids = self.connection.vehicle.getIDList()
            if EGO_ID in vehicle_ids:
                ego_found = True
                self.ego_departed = True
                self.insertion_delay_steps = wait_step + 1
                # 将受控主车固定标记为红色，便于在 SUMO-GUI 中识别。
                try:
                    self.connection.vehicle.setColor(EGO_ID, (255, 0, 0, 255))
                except traci.TraCIException:
                    pass
                break
        if not ego_found:
            self._close_sumo()
            raise RuntimeError(
                "主车在 60 个仿真步内未能进入路网。"
                "请检查 routes.rou.xml 和 network.net.xml。"
            )
        # ----------------------------------------------------
        # 初始化速度和距离
        # ----------------------------------------------------
        self.previous_speed = self.connection.vehicle.getSpeed(EGO_ID)
        self.previous_position = self.connection.vehicle.getPosition(EGO_ID)
        self.previous_distance = self._get_remaining_distance()
        self.previous_acceleration = 0.0
        self.previous_travel_distance = self.connection.vehicle.getDistance(EGO_ID)
        self.background_vehicle_count = self._get_background_vehicle_count()
        # ----------------------------------------------------
        # 返回 observation
        # ----------------------------------------------------
        self.lane_cooldown = 0
        self.lane_potential = 0.0
        self.lane_potential = self._current_lane_potential()
        observation = self._observation()
        info = {
            "action_mask": self._action_mask(),
            "ego_route": self.ego_route,
            "goal_exit_edge": self.exit_edge,
            "ego_depart_position_m": self.ego_depart_position_m,
            "ego_depart_lane": self.ego_depart_lane,
            "route_id": self.route_id,
            "exit_edge": self.exit_edge,
            "traffic_density": self.traffic_density,
            "sumo_seed": self.sumo_seed,
            "traffic_scale": DENSITY_SCALE[self.traffic_density],
            "initial_phase_offset_s": self.initial_phase_offset_s,
            "insertion_delay_steps": self.insertion_delay_steps,
            "background_vehicle_count": self.background_vehicle_count,
            "traffic_vehicle_count": self.background_vehicle_count,
            "total_background_departed": self.total_background_departed,
            "total_background_arrived": self.total_background_arrived,
            "ego_departed": self.ego_departed,
            "ego_present": True
        }
        return observation, info

    # ========================================================
    # 13. step
    # ========================================================
    def step(self, action):
        if self.connection is None:
            raise RuntimeError(
                "SUMO 尚未启动，请先调用 reset()。"
            )
        if not self.action_space.contains(action):
            raise ValueError(f"无效动作：{action}")
        if EGO_ID not in self.connection.vehicle.getIDList():
            observation = np.zeros(self.observation_dim, dtype=np.float32)
            info = {
                "ego_present": False,
                "passed_intersection": self.ego_passed_intersection,
                "collision": self.ego_collision,
                "red_light_violation": self.red_light_violation
            }
            return observation, -100.0, True, False, info
        self.step_count += 1
        # ----------------------------------------------------
        # 记录 step 前状态
        # ----------------------------------------------------
        before_road = self._get_ego_road_id()
        before_speed = self.connection.vehicle.getSpeed(EGO_ID)
        before_position = self.connection.vehicle.getPosition(EGO_ID)
        before_distance = self._get_remaining_distance()
        # 越线前信号灯状态
        before_tls = self._get_signal_for_ego()
        self._cached_signal_before_step = before_tls[2]
        self._cached_tls_link = (
            (before_tls[0], before_tls[1]) if before_tls[0] is not None else None
        )
        # ----------------------------------------------------
        # 执行动作
        # ----------------------------------------------------
        acceleration_action = int(action) % 5
        lane_request = int(action) // 5
        lane_change_requested = lane_request != 0
        lane_change_allowed = False
        lane_before = self.connection.vehicle.getLaneIndex(EGO_ID)
        if lane_change_requested:
            direction = 1 if lane_request == 1 else -1
            lane_change_allowed = self._safe_adjacent_lane(direction) and self.lane_cooldown == 0
            if lane_change_allowed:
                self.connection.vehicle.changeLane(EGO_ID, lane_before + direction, STEP_LENGTH)
        requested_acceleration = ACTION_ACCELERATIONS[acceleration_action]
        self.connection.vehicle.setAcceleration(
            EGO_ID,
            float(requested_acceleration),
            STEP_LENGTH
        )
        # ----------------------------------------------------
        # 推进仿真
        # ----------------------------------------------------
        self.connection.simulationStep()
        # 更新背景交通统计
        self._update_traffic_counters()
        # ----------------------------------------------------
        # 获取 step 后状态
        # ----------------------------------------------------
        vehicle_ids = self.connection.vehicle.getIDList()
        ego_present = EGO_ID in vehicle_ids
        after_road = None
        after_speed = 0.0
        after_position = None
        after_distance = 0.0
        if ego_present:
            after_road = self._get_ego_road_id()
            after_speed = self.connection.vehicle.getSpeed(EGO_ID)
            after_position = self.connection.vehicle.getPosition(EGO_ID)
            after_distance = self._get_remaining_distance()
        lane_change_completed = bool(
            ego_present and after_road == "north_in"
            and self.connection.vehicle.getLaneIndex(EGO_ID) != lane_before
        )
        # ----------------------------------------------------
        # 实际加速度
        # ----------------------------------------------------
        actual_acceleration = (
            after_speed - before_speed
        ) / STEP_LENGTH if ego_present else 0.0
        # ----------------------------------------------------
        # 完整路径进展：使用累计行驶距离
        # ----------------------------------------------------
        if ego_present:
            after_travel_distance = self.connection.vehicle.getDistance(EGO_ID)
            progress = after_travel_distance - self.previous_travel_distance
            progress = float(np.clip(progress, -MAX_SPEED * STEP_LENGTH, MAX_SPEED * STEP_LENGTH))
            self.previous_travel_distance = after_travel_distance
        else:
            progress = 0.0
        # ----------------------------------------------------
        # 越线检测
        # ----------------------------------------------------
        crossed_stop_line = False
        if ego_present:
            crossed_stop_line = self._check_crossing(before_road, after_road)
        # ----------------------------------------------------
        # 通过路口检测
        # ----------------------------------------------------
        arrived = False
        passed = False
        if ego_present:
            if after_road == self.exit_edge:
                passed = self.has_entered_junction
        else:
            try:
                arrived_ids = self.connection.simulation.getArrivedIDList()
                arrived = EGO_ID in arrived_ids
            except traci.TraCIException:
                arrived = False
        if arrived:
            self.ego_arrived = True
        if passed:
            self.ego_passed_intersection = True
        # ----------------------------------------------------
        # 碰撞检测
        # ----------------------------------------------------
        collision_ids = []
        try:
            collision_list = self.connection.simulation.getCollidingVehiclesIDList()
            collision_ids = list(collision_list)
        except traci.TraCIException:
            pass
        collided = EGO_ID in collision_ids
        if collided:
            self.ego_collision = True
        # ----------------------------------------------------
        # 传送检测
        # ----------------------------------------------------
        teleported = False
        try:
            starting_teleport_ids = self.connection.simulation.getStartingTeleportIDList()
            ending_teleport_ids = self.connection.simulation.getEndingTeleportIDList()
            teleported = (
                EGO_ID in starting_teleport_ids
                or EGO_ID in ending_teleport_ids
            )
        except traci.TraCIException:
            pass
        if teleported:
            self.ego_teleported = True
        # ----------------------------------------------------
        # 当前背景车辆数量
        # ----------------------------------------------------
        self.background_vehicle_count = self._get_background_vehicle_count()
        self.lane_cooldown = (LANE_COOLDOWN_STEPS if lane_change_completed
                              else max(0, self.lane_cooldown - 1))
        target_lane = TARGET_LANE.get(self.ego_route)
        missed_lane = bool(
            target_lane is not None and ego_present
            and after_road == "north_in" and after_distance < LANE_DEADLINE_M
            and self.connection.vehicle.getLaneIndex(EGO_ID) != target_lane
        )
        # ----------------------------------------------------
        # 终止条件
        # ----------------------------------------------------
        terminated = bool(
            self.ego_arrived
            or self.ego_passed_intersection
            or self.ego_collision
            or self.ego_teleported
            or self.red_light_violation
            or missed_lane
            or not ego_present
        )
        truncated = bool(
            self.step_count >= self.max_steps
            and not terminated
        )
        # ----------------------------------------------------
        # 奖励函数：进度 + 时间 + 舒适性 + 跟车安全 + 终端奖励
        # ----------------------------------------------------
        reward_progress = 0.0
        reward_time = -0.05
        reward_acceleration = 0.0
        reward_jerk = 0.0
        reward_gap = 0.0
        reward_ttc = 0.0
        reward_terminal = 0.0
        reward_lane = 0.0
        reward_stall = 0.0
        if lane_change_requested:
            reward_lane = -0.05 if lane_change_allowed else -0.3
        potential = self._current_lane_potential() if ego_present else 0.0
        # 势函数塑形：往返换道的净收益不为正；终止状态势能记为 0
        reward_lane += LANE_GAMMA * (0.0 if terminated else potential) - self.lane_potential
        self.lane_potential = potential

        # 1. 前进奖励
        # 使用归一化进度，保证不同速度下奖励尺度相对稳定
        if ego_present:
            normalized_progress = progress / (MAX_SPEED * STEP_LENGTH)
            reward_progress = 2.0 * normalized_progress

        # 2. 时间惩罚
        # 每经过一个仿真步，就产生一定时间成本
        # reward_time = -0.05

        # 3. 加速度惩罚
        # 惩罚过大的纵向加速度，鼓励平稳驾驶
        if ego_present:
            acceleration_ratio = abs(actual_acceleration) / 3.0
            reward_acceleration = -0.03 * acceleration_ratio ** 2

        # 4. 加加速度（Jerk）惩罚
        # 惩罚相邻时刻加速度变化过大
        if ego_present:
            jerk = (actual_acceleration - self.previous_acceleration) / STEP_LENGTH
            jerk_ratio = abs(jerk) / 5.0
            reward_jerk = -0.02 * jerk_ratio ** 2
            self.previous_acceleration = actual_acceleration

        # 5. 跟车安全惩罚
        # 根据当前车速动态计算安全距离
        # 安全距离 = 最小距离 + 期望时距 × 当前速度
        if ego_present:
            gap, leader_speed, leader_present = self._get_leader_info()

            if leader_present > 0:
                safe_gap = max(5.0, 2.0 + 1.5 * after_speed)

                if gap < safe_gap:
                    gap_risk = (safe_gap - gap) / safe_gap
                    reward_gap = -0.5 * gap_risk ** 2

                # 6. TTC（碰撞时间）风险惩罚
                # 只有主车正在接近前车时才计算 TTC
                closing_speed = after_speed - leader_speed

                if closing_speed > 0.1:
                    ttc = gap / closing_speed

                    if ttc < 3.0:
                        ttc_risk = (3.0 - ttc) / 3.0
                        reward_ttc = -0.5 * ttc_risk ** 2

        if ego_present and not terminated and after_road == "north_in" \
                and after_speed < STALL_SPEED_M_S and requested_acceleration <= 0:
            self._get_signal_value()
            gap_now, _, has_leader = self._get_leader_info()
            queued = has_leader > 0 and gap_now < STALL_QUEUE_GAP_M
            at_red = (self.current_signal in ("red", "yellow")
                      and after_distance <= STALL_STOPLINE_M)
            if not queued and not at_red:
                reward_stall = -STALL_PENALTY
        if missed_lane:
            reward_terminal -= MISSED_LANE_PENALTY
        if truncated:
            reward_terminal -= TIMEOUT_PENALTY
        # 7. 碰撞惩罚
        if collided:
            reward_terminal -= 100.0

        # 8. 闯红灯惩罚
        if self.crossing_red_violation:
            reward_terminal -= 100.0

        # 9. 传送惩罚
        if teleported:
            reward_terminal -= 50.0

        # 10. 成功通过路口奖励
        if self.ego_passed_intersection and not self.red_light_violation:
            reward_terminal += 30.0

        # 11. 主车异常消失惩罚
        if not ego_present and not self.ego_arrived:
            reward_terminal -= 100.0

        # ----------------------------------------------------
        # 汇总奖励
        # ----------------------------------------------------
        reward = (
            reward_progress
            + reward_time
            + reward_acceleration
            + reward_jerk
            + reward_gap
            + reward_ttc
            + reward_lane
            + reward_stall
            + reward_terminal
        )
        # ----------------------------------------------------
        # 更新累计奖励
        # ----------------------------------------------------
        self.episode_reward += reward
        # ----------------------------------------------------
        # 构建 observation
        # ----------------------------------------------------
        if ego_present:
            observation = self._observation()
        else:
            observation = np.zeros(self.observation_dim, dtype=np.float32)
        # ----------------------------------------------------
        # 获取当前信号灯
        # ----------------------------------------------------
        current_signal = self.current_signal
        # 当前前车信息同时写入 info，供规则基线和评估脚本使用。
        if ego_present:
            leader_gap_m, leader_speed_m_s, leader_present = self._get_leader_info()
        else:
            leader_gap_m, leader_speed_m_s, leader_present = MAX_LEADER_DISTANCE, 0.0, 0.0
        # ----------------------------------------------------
        # 构建 info
        # ----------------------------------------------------
        info = {
            "ego_route": self.ego_route,
            "goal_exit_edge": self.exit_edge,
            "ego_depart_position_m": self.ego_depart_position_m,
            "ego_depart_lane": self.ego_depart_lane,
            "lane_change_requested": lane_change_requested,
            "lane_change_allowed": lane_change_allowed,
            "lane_change_completed": lane_change_completed,
            "reward_lane": reward_lane,
            "reward_stall": reward_stall,
            "missed_lane": missed_lane,
            "action_mask": self._action_mask() if ego_present else None,
            "route_id": self.route_id,
            "exit_edge": self.exit_edge,
            # 基本信息
            "step": self.step_count,
            "traffic_density": self.traffic_density,
            "sumo_seed": self.sumo_seed,
            "traffic_scale": DENSITY_SCALE[self.traffic_density],
            # 主车状态
            "ego_present": ego_present,
            "ego_departed": self.ego_departed,
            "arrived": self.ego_arrived,
            "passed_intersection": self.ego_passed_intersection,
            # 安全信息
            "collision": self.ego_collision,
            "teleported": self.ego_teleported,
            "red_light_violation": self.red_light_violation,
            "crossing_red_violation": self.crossing_red_violation,
            "signal_boundary_uncertain": self.signal_boundary_uncertain,
            "crossing_signal_uncertain": self.crossing_signal_uncertain,
            "crossed_stop_line": crossed_stop_line,
            "signal_before_crossing": self.signal_before_crossing,
            "signal_after_crossing": self.signal_after_crossing,
            "current_signal": current_signal,
            # 运动信息
            "progress_m": progress,
            # 奖励分项
            "reward_progress": reward_progress,
            "reward_time": reward_time,
            "reward_acceleration": reward_acceleration,
            "reward_jerk": reward_jerk,
            "reward_gap": reward_gap,
            "reward_ttc": reward_ttc,
            "reward_terminal": reward_terminal,
            "speed_m_s": after_speed,
            "leader_gap_m": float(leader_gap_m),
            "leader_speed_m_s": float(leader_speed_m_s),
            "leader_present": bool(leader_present > 0),
            "requested_acceleration": requested_acceleration,
            "actual_acceleration_m_s2": actual_acceleration,
            "remaining_distance_m": after_distance,
            # 交通流信息
            "traffic_vehicle_count": self.background_vehicle_count,
            "background_vehicle_count": self.background_vehicle_count,
            "total_background_departed": self.total_background_departed,
            "total_background_arrived": self.total_background_arrived,
            # 其他
            "safety_interventions": None,
            "episode_reward": self.episode_reward,
            "terminated": terminated,
            "truncated": truncated
        }
        # ----------------------------------------------------
        # GUI 控制
        # ----------------------------------------------------
        if self.render_mode == "human":
            try:
                self.connection.gui.setSchema("View #0", "real world")
            except traci.TraCIException:
                pass
        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info
        )

    # ========================================================
    # 14. render
    # ========================================================
    def render(self):
        if self.render_mode == "human":
            return None
        return None

    # ========================================================
    # 15. close
    # ========================================================
    def close(self):
        self._close_sumo()

    # ========================================================
    # 16. 其他辅助方法
    # ========================================================
    def get_episode_statistics(self):
        """
        获取当前 episode 的统计信息。
        """
        return {
            "traffic_density": self.traffic_density,
            "initial_phase_offset_s": self.initial_phase_offset_s,
            "insertion_delay_steps": self.insertion_delay_steps,
            "episode_reward": self.episode_reward,
            "episode_steps": self.step_count,
            "passed_intersection": self.ego_passed_intersection,
            "arrived": self.ego_arrived,
            "collision": self.ego_collision,
            "teleported": self.ego_teleported,
            "red_light_violation": self.red_light_violation,
            "signal_boundary_uncertain": self.signal_boundary_uncertain,
            "background_vehicle_count": self.background_vehicle_count,
            "total_background_departed": self.total_background_departed,
            "total_background_arrived": self.total_background_arrived
        }
