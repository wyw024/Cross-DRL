"""Helpers shared by the three training scripts (no SUMO / PyTorch import here)."""

import math

import numpy as np

DENSITIES = ("low", "medium", "high")
ROUTES = ("straight", "left", "right")
DENSITY_CHOICES = (*DENSITIES, "extreme", "mixed")

# Training environment seeds live far away from the test seeds (default 1000..1049):
#   env_seed = TRAIN_SEED_BASE + train_seed * TRAIN_SEED_STRIDE + episode
# so that no training scenario can reappear in the evaluation.
TRAIN_SEED_BASE = 100_000
TRAIN_SEED_STRIDE = 10_000


def env_seed(train_seed, episode):
    if episode >= TRAIN_SEED_STRIDE:
        raise ValueError(f"episodes must stay below {TRAIN_SEED_STRIDE}")
    return TRAIN_SEED_BASE + int(train_seed) * TRAIN_SEED_STRIDE + int(episode)


def auto_epsilon_decay(start, end, episodes, reach_fraction=0.7):
    """Per-episode multiplicative decay that brings epsilon from `start` to `end`
    after reach_fraction * episodes episodes (then it stays at `end`)."""
    if not 0 < end <= start:
        raise ValueError("need 0 < epsilon_min <= epsilon_start")
    if not 0 < reach_fraction <= 1:
        raise ValueError("--epsilon-reach must be in (0, 1]")
    steps = max(1, int(round(episodes * reach_fraction)))
    return (end / start) ** (1.0 / steps)


def resolve_epsilon_decay(value, start, end, episodes, reach_fraction):
    """`value` is 'auto' or a float string."""
    if str(value).lower() == "auto":
        return auto_epsilon_decay(start, end, episodes, reach_fraction)
    decay = float(value)
    if not 0 < decay <= 1:
        raise ValueError("--epsilon-decay must be 'auto' or in (0, 1]")
    return decay


DEFAULT_ROUTE_WEIGHTS = {"straight": 0.2, "left": 0.4, "right": 0.4}
VALIDATION_SEED = 2000      # 与训练种子、测试种子都不重叠


def run_validation(env, agent, episodes, seed=VALIDATION_SEED):
    """Greedy episodes on every density x route; returns (pass_rate, mean_reward)."""
    passed, rewards = 0, []
    for density in DENSITIES:
        for route in ROUTES:
            for index in range(episodes):
                observation, info = env.reset(seed=seed + index,
                                              options={"density": density, "ego_route": route})
                total, done = 0.0, False
                while not done:
                    action = agent.select_action(observation, info, training=False)
                    observation, reward, terminated, truncated, info = env.step(action)
                    total += reward
                    done = terminated or truncated
                passed += int(bool(info.get("passed_intersection"))
                              and not info.get("collision")
                              and info.get("red_light_violation") is not True
                              and not info.get("teleported"))
                rewards.append(total)
    return passed / len(rewards), float(np.mean(rewards))


class Validator:
    """Periodically evaluates greedily, logs the score and saves the best model."""

    def __init__(self, interval, episodes, log_path, model_path):
        self.interval, self.episodes = int(interval), int(episodes)
        self.log_path, self.model_path = log_path, model_path
        self.best = None
        if self.interval > 0:
            log_path.write_text("episode,pass_rate,mean_reward,is_best\n", encoding="utf-8")
            model_path.unlink(missing_ok=True)

    def step(self, episode, last_episode, env, agent):
        if self.interval <= 0 or (episode % self.interval and episode != last_episode):
            return
        score = run_validation(env, agent, self.episodes)
        is_best = self.best is None or score > self.best
        if is_best:
            self.best = score
            agent.save(self.model_path)
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(f"{episode},{score[0]:.4f},{score[1]:.4f},{int(is_best)}\n")
        print(f"  [validation] episode {episode}: pass_rate={score[0]:.1%} "
              f"reward={score[1]:.2f}{'  (new best)' if is_best else ''}")


def add_common_args(parser):
    parser.add_argument("--route-weights", type=float, nargs=3, default=None,
                        metavar=("STRAIGHT", "LEFT", "RIGHT"),
                        help="route sampling weights (default 0.2 0.4 0.4)")
    parser.add_argument("--val-interval", type=int, default=50,
                        help="validate every N episodes and keep the best model (0 = off)")
    parser.add_argument("--val-episodes", type=int, default=5,
                        help="validation episodes per density x route")


def check_common_args(parser, args):
    if args.gamma != 0.99:
        parser.error("lane potential shaping assumes --gamma 0.99")
    weights = args.route_weights
    if weights is not None and (min(weights) < 0 or sum(weights) <= 0):
        parser.error("--route-weights must be non-negative and not all zero")


def route_weights(args):
    """Sampling weights aligned with args.routes."""
    if args.route_weights is not None:
        table = dict(zip(ROUTES, args.route_weights))
    else:
        table = DEFAULT_ROUTE_WEIGHTS
    return [table[r] for r in args.routes]


class ScenarioSampler:
    """Chooses (density, route) for every training episode, reproducibly.

    density: one of low / medium / high / extreme, or 'mixed' = uniform over low/medium/high
    routes : subset of straight / left / right; several routes are sampled uniformly
    """

    def __init__(self, density, routes, seed, weights=None):
        if density not in DENSITY_CHOICES:
            raise ValueError(f"density must be one of {DENSITY_CHOICES}")
        routes = tuple(routes)
        if not routes or any(r not in ROUTES for r in routes):
            raise ValueError(f"routes must be a non-empty subset of {ROUTES}")
        self.density = density
        self.routes = routes
        self.rng = np.random.default_rng(10_007 + int(seed))
        self.probabilities = None
        if weights is not None:
            total = float(sum(weights))
            if total <= 0:
                raise ValueError("route weights of the selected routes sum to zero")
            self.probabilities = [w / total for w in weights]

    def sample(self):
        density = (str(self.rng.choice(DENSITIES)) if self.density == "mixed"
                   else self.density)
        route = (self.routes[0] if len(self.routes) == 1
                 else str(self.rng.choice(self.routes, p=self.probabilities)))
        return density, route


def moving_average(values, window):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return values
    out = np.empty_like(values)
    total = 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        out[i] = total / min(i + 1, window)
    return out


def describe_schedule(decay, start, end, episodes):
    """Human-readable epsilon schedule for the console."""
    if decay >= 1:
        return f"epsilon fixed at {start:g}"
    reach = math.log(end / start) / math.log(decay)
    shown = "never" if reach > episodes else f"episode {int(math.ceil(reach))}"
    return f"epsilon {start:g} -> {end:g} (decay {decay:.5f}/episode, reaches the floor at {shown})"
