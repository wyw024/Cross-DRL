"""Real-SUMO checks for the optional goal-conditioned lane-change task."""

import unittest

from environment.sumo_env import IntersectionEnv


class LaneChangeControlTest(unittest.TestCase):
    def test_random_spawn_is_reproducible_and_goal_is_visible(self):
        env = IntersectionEnv(traffic_density="low", ego_route="left",
                              lane_change_control=True, randomize_ego_spawn=True)
        try:
            first_obs, first = env.reset(seed=2, options={"initial_signal_phase": 2})
            second_obs, second = env.reset(seed=2, options={"initial_signal_phase": 2})
            self.assertEqual(env.action_space.n, 15)
            self.assertEqual(first_obs.shape, (13,))
            self.assertTrue(env.observation_space.contains(first_obs))
            self.assertEqual(first["goal_exit_edge"], "east_out")
            self.assertEqual(first["ego_depart_position_m"], second["ego_depart_position_m"])
            self.assertEqual(first["ego_depart_lane"], second["ego_depart_lane"])
            self.assertGreaterEqual(first["ego_depart_position_m"], 20.0)
            self.assertLessEqual(first["ego_depart_position_m"], 80.0)
            self.assertEqual(first_obs[7:10].tolist(), [0.0, 1.0, 0.0])
            self.assertEqual(first_obs.tolist(), second_obs.tolist())
            _, third = env.reset(seed=3, options={"initial_signal_phase": 2})
            self.assertNotEqual(first["ego_depart_position_m"], third["ego_depart_position_m"])
        finally:
            env.close()

    def test_requested_lane_change_is_safe_and_executed(self):
        env = IntersectionEnv(traffic_density="low", ego_route="left",
                              lane_change_control=True, randomize_ego_spawn=True)
        try:
            observation, info = env.reset(seed=2, options={"initial_signal_phase": 2})
            self.assertEqual(info["ego_depart_lane"], "0")
            self.assertEqual(env.connection.vehicle.getLaneIndex("ego"), 0)
            self.assertEqual(observation[11], 1.0)
            _, _, _, _, info = env.step(9)  # left lane change + acceleration action 4
            self.assertTrue(info["lane_change_requested"])
            self.assertTrue(info["lane_change_allowed"])
            self.assertTrue(info["lane_change_completed"])
            self.assertEqual(env.connection.vehicle.getLaneIndex("ego"), 1)
            self.assertFalse(info["collision"])
        finally:
            env.close()

    def test_out_of_range_lane_request_is_rejected(self):
        env = IntersectionEnv(traffic_density="low", ego_route="left",
                              lane_change_control=True, randomize_ego_spawn=True)
        try:
            observation, info = env.reset(seed=0, options={"initial_signal_phase": 2})
            self.assertEqual(env.connection.vehicle.getLaneIndex("ego"), 1)
            self.assertEqual(observation[11], 0.0)
            _, _, _, _, info = env.step(9)
            self.assertTrue(info["lane_change_requested"])
            self.assertFalse(info["lane_change_allowed"])
            self.assertFalse(info["lane_change_completed"])
            self.assertEqual(info["reward_lane"], -0.3)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
