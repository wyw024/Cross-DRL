"""Check that the demonstration car stops near the SUMO stop line."""

import unittest

from baseline.rule_based import RuleBasedAgent
from environment.sumo_env import IntersectionEnv


class RuleBasedStopLineTest(unittest.TestCase):
    def test_red_light_stop_is_close_and_safe(self):
        for seed in (42, 43, 44):
            with self.subTest(seed=seed):
                env = IntersectionEnv(
                    traffic_density="low", ego_route="straight",
                    lane_change_control=True, randomize_ego_spawn=True,
                )
                agent = RuleBasedAgent()
                try:
                    observation, info = env.reset(
                        seed=seed, options={"initial_signal_phase": 2}
                    )
                    stop_distances = []
                    for _ in range(90):
                        action = agent.select_action(observation, info)
                        observation, _, terminated, truncated, info = env.step(action)
                        if info["current_signal"] == "red" and info["speed_m_s"] < 0.5:
                            stop_distances.append(info["remaining_distance_m"])
                        if terminated or truncated:
                            break
                    self.assertTrue(stop_distances)
                    self.assertGreaterEqual(min(stop_distances), 1.0)
                    self.assertLessEqual(min(stop_distances), 5.0)
                    self.assertTrue(info["passed_intersection"])
                    self.assertFalse(info["collision"])
                    self.assertFalse(info["red_light_violation"])
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
