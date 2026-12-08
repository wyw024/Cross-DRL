"""Real-SUMO and agent checks for the lane-change task: mask, shaping, cooldown, deadline."""

import contextlib
import io
import unittest

import numpy as np

from algorithms.q_learning import QLearningAgent
from environment.sumo_env import IntersectionEnv


class LaneTaskTest(unittest.TestCase):
    def make(self, route="left"):
        env = IntersectionEnv(traffic_density="low", ego_route=route)
        self.addCleanup(env.close)
        return env

    def test_observation_and_mask(self):
        env = self.make()
        obs, info = env.reset(seed=0, options={"initial_signal_phase": 2})  # starts on lane 1
        self.assertEqual(obs.shape, (16,))
        self.assertTrue(env.observation_space.contains(obs))
        self.assertTrue(info["action_mask"][:5].all())
        self.assertFalse(info["action_mask"][5:10].any())   # there is no lane further left
        self.assertEqual(obs[13], 0.0)

    def test_lane_round_trip_is_not_profitable_and_cooldown_applies(self):
        env = self.make()
        obs, info = env.reset(seed=2, options={"initial_signal_phase": 2})  # starts on lane 0
        self.assertEqual(obs[13], 1.0)
        _, _, _, _, info = env.step(7)                      # into the target lane
        self.assertTrue(info["lane_change_completed"])
        total = info["reward_lane"]
        self.assertFalse(info["action_mask"][5:].any())     # cooling down
        for step in range(15):                               # wait for cooldown and a safe gap
            _, _, _, _, info = env.step(3)
            total += info["reward_lane"]
            if info["action_mask"][10:].any():
                break
        self.assertGreaterEqual(step, 2)
        self.assertTrue(info["action_mask"][10:].any())
        _, _, _, _, info = env.step(12)                     # back out again
        self.assertTrue(info["lane_change_completed"])
        total += info["reward_lane"]
        self.assertLess(total, 0.0)

    def test_wrong_lane_terminates_at_the_deadline(self):
        env = self.make()
        env.reset(seed=2, options={"initial_signal_phase": 0})
        for _ in range(120):
            _, _, terminated, truncated, info = env.step(3)  # never changes lane
            if terminated or truncated:
                break
        self.assertTrue(terminated)
        self.assertTrue(info["missed_lane"])
        self.assertLessEqual(info["reward_terminal"], -50.0)
        self.assertLess(info["remaining_distance_m"], 30.0)

    def test_unjustified_stop_and_timeout_are_penalised(self):
        env = IntersectionEnv(traffic_density="low", ego_route="straight", max_steps=3)
        self.addCleanup(env.close)
        env.reset(seed=2, options={"initial_signal_phase": 0})
        for _ in range(3):
            _, _, _, truncated, info = env.step(0)           # brakes far upstream
        self.assertTrue(truncated)
        self.assertLess(info["reward_stall"], 0.0)
        self.assertEqual(info["reward_terminal"], -30.0)

    def test_agent_respects_masks(self):
        agent = QLearningAgent()
        obs = np.zeros(16, dtype=np.float32)
        obs[7] = 1.0
        mask = np.zeros(15, dtype=bool)
        mask[2] = True
        for training in (True, False):
            for _ in range(20):
                self.assertEqual(agent.select_action(obs, {"action_mask": mask}, training), 2)
        state = agent.discretizer.discretize(obs)
        agent.q_table[state][5] = 100.0                      # invalid in the next state
        agent.learn(obs, 2, 1.0, obs, False, next_mask=mask)
        self.assertAlmostEqual(float(agent.q_table[state][2]), 0.1, places=5)


if __name__ == "__main__":
    unittest.main()
