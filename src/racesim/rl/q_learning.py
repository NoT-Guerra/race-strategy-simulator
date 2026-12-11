"""Tabular Q-learning agent for pit-stop timing.

The state space is small enough (lap x tyre age x compound x Safety Car x
rule flag x stops) for a lookup table, which keeps the agent transparent and
fast to train on a laptop without a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..optimizer import best_strategy
from ..race import Scenario, simulate_race
from .env import STAY_OUT, Observation, PitStopEnv


@dataclass
class TrainingLog:
    race_times: list[float] = field(default_factory=list)
    epsilons: list[float] = field(default_factory=list)


class QLearningAgent:
    """Epsilon-greedy tabular Q-learning.

    Exploration is biased towards staying out (``explore_pit_prob``): a
    uniformly random policy would pit almost every lap and never see a
    realistic race.
    """

    def __init__(
        self,
        env: PitStopEnv,
        *,
        alpha: float = 0.02,
        gamma: float = 1.0,
        max_age: int = 45,
        age_bucket: int = 2,
        explore_pit_prob: float = 0.06,
        min_visits: int = 10,
        init_margin: float = 2.0,
        seed: int | None = 0,
    ) -> None:
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.max_age = max_age
        self.age_bucket = age_bucket
        self.explore_pit_prob = explore_pit_prob
        self.rng = np.random.default_rng(seed)
        shape = (
            env.track.laps + 1,
            max_age // age_bucket + 1,
            len(env.compounds),
            2,
            2,
            env.max_stops + 1,
            env.n_actions,
        )
        # Pessimistic initialisation: the remaining time of the best clean
        # one-stop race, minus a margin of two pit stops. Rarely visited
        # states therefore look worse than well-explored ones, which keeps
        # the greedy policy away from poorly estimated corners of the table.
        init = _baseline_value_to_go(env) - init_margin * env.track.pit_loss
        self.q = np.broadcast_to(init.reshape(-1, *([1] * (len(shape) - 1))), shape).copy()
        # Visit counts: an action is only trusted once it has been tried.
        self.visits = np.zeros(shape, dtype=np.int32)
        self.min_visits = min_visits

    def _idx(self, obs: Observation) -> tuple[int, ...]:
        return obs.as_index(self.max_age, self.age_bucket)

    def _best(self, obs: Observation) -> tuple[int, float]:
        """Best trusted action and its value in ``obs``."""
        idx = self._idx(obs)
        values = self.q[idx]
        if not self._can_pit(obs):
            return STAY_OUT, float(values[STAY_OUT])
        trusted = self.visits[idx] >= self.min_visits
        trusted[STAY_OUT] = True
        masked = np.where(trusted, values, -np.inf)
        a = int(np.argmax(masked))
        return a, float(masked[a])

    def greedy_action(self, obs: Observation) -> int:
        return self._best(obs)[0]

    def act(self, obs: Observation, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            if self._can_pit(obs) and self.rng.random() < self.explore_pit_prob:
                return int(self.rng.integers(1, self.env.n_actions))
            return STAY_OUT
        return self.greedy_action(obs)

    def _can_pit(self, obs: Observation) -> bool:
        return obs.stops < self.env.max_stops and obs.lap < self.env.track.laps

    def train(
        self,
        episodes: int = 30_000,
        *,
        eps_start: float = 1.0,
        eps_end: float = 0.02,
        decay_fraction: float = 0.8,
        exploring_starts: float = 0.5,
    ) -> TrainingLog:
        """Train for ``episodes`` races; epsilon decays linearly.

        A fraction ``exploring_starts`` of the episodes start from a random
        mid-race state (see :meth:`PitStopEnv.reset`); only full races are
        recorded in the training log.
        """
        log = TrainingLog()
        decay_steps = max(1, int(episodes * decay_fraction))
        for ep in range(episodes):
            eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / decay_steps)
            random_start = self.rng.random() < exploring_starts
            obs = self.env.reset(random_start=random_start)
            done = False
            info: dict = {}
            episode = []
            while not done:
                action = self.act(obs, eps)
                next_obs, reward, done, info = self.env.step(action)
                episode.append((obs, action, reward, next_obs))
                if next_obs is not None:
                    obs = next_obs
            # Update in reverse order: with a 50+ lap horizon this propagates the
            # end-of-race outcome back to the early pit decisions in one pass.
            for obs, action, reward, next_obs in reversed(episode):
                idx = self._idx(obs) + (action,)
                target = reward
                if next_obs is not None:
                    target += self.gamma * self._best(next_obs)[1]
                self.visits[idx] += 1
                lr = max(self.alpha, 1.0 / self.visits[idx])
                self.q[idx] += lr * (target - self.q[idx])
            if not random_start:
                log.race_times.append(info["total_time"])
                log.epsilons.append(eps)
        return log

    def run_race(self, scenario: Scenario | None = None) -> dict:
        """Race greedily; returns ``{"total_time", "pit_laps"}``."""
        obs = self.env.reset(scenario)
        done = False
        info: dict = {}
        while not done:
            obs, _, done, info = self.env.step(self.greedy_action(obs))
        return info


def _baseline_value_to_go(env: PitStopEnv) -> np.ndarray:
    """``v[lap]`` = minus the remaining race time (relative to base pace) of the best one-stop."""
    track = env.track
    result = simulate_race(track, best_strategy(track, stops=1).strategy)
    deltas = np.array(result.lap_times) - track.base_lap_time
    to_go = np.zeros(track.laps + 1)
    to_go[1:] = -np.cumsum(deltas[::-1])[::-1]
    return to_go
