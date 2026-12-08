"""Smoke tests against real SUMO: preselected north-entry routes."""
import unittest
from environment.sumo_env import IntersectionEnv, TARGET_LANE


class EgoRouteTest(unittest.TestCase):
    def test_routes(self):
        for route, exit_edge in [('straight', 'south_out'), ('left', 'east_out'), ('right', 'west_out')]:
            with self.subTest(route=route):
                env = IntersectionEnv(traffic_density='low', ego_route=route, randomize_signal_phase=False)
                try:
                    obs, info = env.reset(seed=42)
                    self.assertEqual(obs.shape, (16,))
                    self.assertEqual(env.action_space.n, 15)
                    self.assertEqual((info['ego_route'], info['exit_edge']), (route, exit_edge))
                    target = TARGET_LANE.get(route)
                    saw_crossing = False
                    for _ in range(300):
                        lane = env.connection.vehicle.getLaneIndex('ego')
                        action = 4                      # accelerate
                        if target is not None and lane != target and info['action_mask'][5:].any():
                            action = (5 if target > lane else 10) + 4   # request the needed lane change
                        obs, _, terminated, truncated, info = env.step(action)
                        self.assertTrue(env.observation_space.contains(obs))
                        saw_crossing |= info['crossed_stop_line']
                        if terminated or truncated:
                            break
                    self.assertTrue(saw_crossing)
                    self.assertTrue(terminated and not truncated and info['passed_intersection'])
                    self.assertEqual(info['exit_edge'], exit_edge)
                    self.assertFalse(info['collision'] or info['teleported'])
                finally:
                    env.close()

    def test_invalid_route(self):
        env = IntersectionEnv()
        try:
            with self.assertRaises(ValueError):
                env.reset(options={'ego_route': 'invalid'})
        finally:
            env.close()

    def test_reset_options_switch_routes(self):
        env = IntersectionEnv(traffic_density='low', randomize_signal_phase=False)
        try:
            for route, expected in [('left', 'east_out'), ('right', 'west_out'), ('straight', 'south_out')]:
                obs, info = env.reset(seed=42, options={'ego_route': route})
                self.assertEqual((info['ego_route'], info['exit_edge']), (route, expected))
                self.assertEqual(env.connection.vehicle.getRoute('ego'), ('north_in', expected))
                self.assertTrue(env.observation_space.contains(obs))
        finally:
            env.close()

    def test_forced_red_phase(self):
        env = IntersectionEnv(traffic_density='low', randomize_signal_phase=False)
        try:
            observation, info = env.reset(seed=42, options={'initial_signal_phase': 2})
            self.assertEqual(env.connection.trafficlight.getPhase('junction'), 2)
            self.assertEqual(info['initial_phase_offset_s'], 45)
            self.assertEqual(observation[2], 0.0)
        finally:
            env.close()

    def test_invalid_forced_phase(self):
        env = IntersectionEnv()
        try:
            with self.assertRaises(ValueError):
                env.reset(options={'initial_signal_phase': 4})
            self.assertIsNone(env.connection)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
