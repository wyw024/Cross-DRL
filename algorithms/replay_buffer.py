"""Uniform experience replay with reproducible sampling."""

from collections import deque
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity=20_000, seed=42):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.items = deque(maxlen=capacity)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def add(self, observation, action, reward, next_observation, terminated, next_mask=None):
        self.items.append((
            np.asarray(observation, dtype=np.float32).copy(), int(action),
            float(reward), np.asarray(next_observation, dtype=np.float32).copy(),
            bool(terminated),
            None if next_mask is None else np.asarray(next_mask, dtype=bool).copy(),
        ))

    def sample(self, batch_size, action_count=None):
        """action_count 给定时额外返回下一状态的合法动作掩码。"""
        if batch_size <= 0 or batch_size > len(self):
            raise ValueError("invalid batch size")
        batch = [self.items[i] for i in self.rng.choice(len(self), batch_size, replace=False)]
        observations, actions, rewards, next_observations, terminated, masks = zip(*batch)
        result = (
            np.stack(observations), np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32), np.stack(next_observations),
            np.asarray(terminated, dtype=np.float32),
        )
        if action_count is None:
            return result
        return result + (np.stack([np.ones(action_count, dtype=bool) if m is None else m
                                   for m in masks]),)
