"""A minimal, dependency-free pit-stop decision environment.

The interface mirrors Gymnasium (``reset`` / ``step``) so the environment can
be wrapped for deep RL libraries, but it has no dependencies beyond NumPy.

At the start of every lap the agent sees the race state and chooses whether to
stay out or to pit at the end of the lap (and which compound to fit). The
reward is minus the time lost on the lap (see :meth:`PitStopEnv.step`), so
maximising the return minimises the race time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import TrackConfig
from ..laptime import lap_time
from ..race import Scenario

STAY_OUT = 0


@dataclass(frozen=True)
class Observation:
    lap: int
    tyre_age: int
    compound: int
    safety_car: bool
    two_compounds_used: bool
    stops: int

    def as_index(self, max_age: int, age_bucket: int = 1) -> tuple[int, int, int, int, int, int]:
        return (
            self.lap,
            min(self.tyre_age, max_age) // age_bucket,
            self.compound,
            int(self.safety_car),
            int(self.two_compounds_used),
            self.stops,
        )


class PitStopEnv:
    """Single-car race where the agent decides when to pit.

    Args:
        track: Track configuration.
        start_compound: Compound fitted at the start of the race.
        max_stops: Pit requests beyond this number are ignored.
        rule_penalty: Penalty (s) for finishing without using two compounds.
        seed: Seed for the Safety Car and lap-noise generator.

    Actions:
        ``0`` stays out; ``i >= 1`` pits at the end of the lap for compound
        ``compound_names[i - 1]``.
    """

    def __init__(
        self,
        track: TrackConfig,
        start_compound: str = "MEDIUM",
        *,
        max_stops: int = 3,
        rule_penalty: float = 100.0,
        seed: int | None = None,
    ) -> None:
        self.track = track
        self.compound_names = list(track.compounds)
        self.compounds = [track.compounds[n] for n in self.compound_names]
        self.start_compound = self.compound_names.index(start_compound.upper())
        self.max_stops = max_stops
        self.rule_penalty = rule_penalty
        self.rng = np.random.default_rng(seed)
        self.n_actions = 1 + len(self.compounds)
        self.scenario: Scenario | None = None

    # -- Gymnasium-like API -------------------------------------------------
    def reset(self, scenario: Scenario | None = None, *, random_start: bool = False) -> Observation:
        """Start a new race.

        With ``random_start=True`` the episode begins mid-race from a random
        (but consistent) state: lap, compound, tyre age and stops are drawn at
        random. These "exploring starts" let a tabular agent see states that a
        normal race would rarely reach.
        """
        self.scenario = scenario if scenario is not None else Scenario.sample(self.track, self.rng)
        self.lap = 1
        self.age = 0.0
        self.compound = self.start_compound
        self.used = {self.compound}
        self.stops = 0
        if random_start:
            self.lap = int(self.rng.integers(1, self.track.laps))
            self.compound = int(self.rng.integers(len(self.compounds)))
            self.age = float(self.rng.integers(0, min(self.lap, 40)))
            self.stops = int(self.rng.integers(0, min(self.max_stops, self.lap // 6 + 1)))
            self.used = {self.compound}
            if self.stops > 0 and self.rng.random() < 0.8:
                other = int(self.rng.integers(len(self.compounds) - 1))
                self.used.add((self.compound + 1 + other) % len(self.compounds))
            if self.rng.random() < 0.5:
                # Safety Car laps are rare; start half of these episodes under one.
                length = int(self.rng.integers(self.track.sc_min_laps, self.track.sc_max_laps + 1))
                extra = range(self.lap, min(self.lap + length, self.track.laps))
                self.scenario = Scenario(self.scenario.sc_laps | frozenset(extra), self.scenario.noise)
        self.total_time = 0.0
        self.pit_laps: list[int] = []
        return self._observe()

    def step(self, action: int) -> tuple[Observation | None, float, bool, dict]:
        if self.scenario is None:
            raise RuntimeError("Call reset() before step()")
        track = self.track
        under_sc = self.lap in self.scenario.sc_laps
        t = lap_time(track, self.compounds[self.compound], self.age, self.lap, safety_car=under_sc)
        noise = 0.0 if under_sc else self.scenario.noise_at(self.lap)
        t += noise
        self.age += track.sc_tyre_wear if under_sc else 1.0

        if action != STAY_OUT and self.can_pit():
            t += track.sc_pit_loss if under_sc else track.pit_loss
            self.compound = action - 1
            self.used.add(self.compound)
            self.age = 0.0
            self.stops += 1
            self.pit_laps.append(self.lap)

        self.total_time += t
        # Reward = minus the time lost against the reference pace of this lap.
        # Everything the agent cannot influence (lap noise, the slow Safety Car
        # laps themselves) is removed: the optimal policy is unchanged, but the
        # variance of the returns drops by an order of magnitude.
        reference = track.base_lap_time * (track.sc_lap_factor if under_sc else 1.0)
        reward = -(t - reference - noise)
        done = self.lap == track.laps
        if done:
            if len(self.used) < 2:
                reward -= self.rule_penalty
            return None, reward, True, {"total_time": self.total_time, "pit_laps": self.pit_laps}
        self.lap += 1
        return self._observe(), reward, False, {}

    # -- helpers -------------------------------------------------------------
    def can_pit(self) -> bool:
        return self.stops < self.max_stops and self.lap < self.track.laps

    def _observe(self) -> Observation:
        assert self.scenario is not None
        return Observation(
            lap=self.lap,
            tyre_age=int(self.age),
            compound=self.compound,
            safety_car=self.lap in self.scenario.sc_laps,
            two_compounds_used=len(self.used) >= 2,
            stops=self.stops,
        )
