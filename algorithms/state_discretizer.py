"""
将 IntersectionEnv 的 16 维连续观测离散化，供表格型 Q-learning 使用。

观测顺序必须与 environment/sumo_env.py 一致：
0 speed  1 remaining  2 signal  3 gap  4 leader_speed  5 relative_speed  6 leader_present
7-9 目标出口 one-hot（直行/左转/右转）  10 当前车道  11 左换道安全  12 右换道安全
13 需要换道方向  14 距换道截止点余量  15 当前相位剩余时间
其中 13、14 由目标出口、当前车道和 remaining 分箱（含 30 m 分界）覆盖，只额外使用 15。
"""

import numpy as np

OBSERVATION_DIM = 16


class StateDiscretizer:
    """使用固定阈值将 16 维连续观测映射为离散状态。"""

    def __init__(self):
        # 相位剩余时间（归一化到 42 s）
        self.signal_time_bins = np.array([0.15, 0.40], dtype=np.float32)
        # 速度、前车速度
        self.speed_bins = np.array([0.15, 0.35, 0.55, 0.75], dtype=np.float32)
        # 距信号灯：0.12 对应 30 m 换道截止点
        self.remaining_bins = np.array([0.04, 0.10, 0.12, 0.20, 0.40, 0.70], dtype=np.float32)
        # 信号灯：红灯 0、黄灯 0.5、绿灯 1
        self.signal_bins = np.array([0.25, 0.75], dtype=np.float32)
        # 与前车距离
        self.gap_bins = np.array([0.05, 0.10, 0.20, 0.40], dtype=np.float32)
        # 相对速度
        self.relative_speed_bins = np.array([-0.50, -0.20, 0.20, 0.50], dtype=np.float32)

        self.state_shape = (
            5,                             # speed
            len(self.remaining_bins) + 1,  # remaining
            3,                             # signal
            5,                             # gap
            5,                             # leader_speed
            5,                             # relative_speed
            2,                             # leader_present
            3, 2, 2, 2,                    # goal, lane, safe-left, safe-right
            3,                             # signal phase remaining time
        )

    @staticmethod
    def _digitize(value, bins):
        return int(np.digitize(value, bins))

    def discretize(self, observation):
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape != (OBSERVATION_DIM,):
            raise ValueError(f"状态必须是{OBSERVATION_DIM}维，当前收到的形状为 {obs.shape}")
        if not np.all(np.isfinite(obs)):
            raise ValueError("状态中包含 NaN 或 Inf")

        signal_time = self._digitize(obs[15], self.signal_time_bins)
        obs = np.clip(obs[:13],
                      np.array([0, 0, 0, 0, 0, -1, 0] + [0] * 6, dtype=np.float32),
                      np.array([1] * 13, dtype=np.float32))
        return (
            self._digitize(obs[0], self.speed_bins),
            self._digitize(obs[1], self.remaining_bins),
            self._digitize(obs[2], self.signal_bins),
            self._digitize(obs[3], self.gap_bins),
            self._digitize(obs[4], self.speed_bins),
            self._digitize(obs[5], self.relative_speed_bins),
            int(obs[6] >= 0.5),
            int(np.argmax(obs[7:10])), int(obs[10] >= 0.5),
            int(obs[11] >= 0.5), int(obs[12] >= 0.5),
            signal_time,
        )

    def get_state_shape(self):
        return self.state_shape

    def get_num_states(self):
        return int(np.prod(self.state_shape))
