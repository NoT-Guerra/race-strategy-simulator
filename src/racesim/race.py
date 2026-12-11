"""Lap-by-lap race simulation for a single car."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import TrackConfig
from .laptime import lap_time
from .strategy import Strategy


@dataclass(frozen=True)
class Scenario:
    """Random events shared by every strategy in a Monte Carlo run.

    Using the same scenario for all strategies (common random numbers) means
    differences in race time come from the strategy, not from luck.

    Attributes:
        sc_laps: Laps run behind the Safety Car (1-indexed).
        noise: Lap-time noise for each lap (s), length ``track.laps``.
    """

    sc_laps: frozenset[int] = frozenset()
    noise: np.ndarray | None = None

    @classmethod
    def sample(cls, track: TrackConfig, rng: np.random.Generator) -> Scenario:
        return cls(sc_laps=sample_safety_cars(track, rng), noise=rng.normal(0.0, track.lap_noise, track.laps))

    def noise_at(self, lap: int) -> float:
        return 0.0 if self.noise is None else float(self.noise[lap - 1])


def sample_safety_cars(track: TrackConfig, rng: np.random.Generator) -> frozenset[int]:
    """Draw the laps run under Safety Car.

    A Safety Car can be deployed on any lap from lap 2 onwards with probability
    ``track.sc_probability``; it stays out for a random number of laps and
    always ends before the final lap.
    """
    laps: set[int] = set()
    lap = 2
    while lap < track.laps:
        if rng.random() < track.sc_probability:
            length = int(rng.integers(track.sc_min_laps, track.sc_max_laps + 1))
            end = min(lap + length, track.laps)
            laps.update(range(lap, end))
            lap = end + 1
        else:
            lap += 1
    return frozenset(laps)


@dataclass
class RaceResult:
    strategy: Strategy
    lap_times: list[float] = field(default_factory=list)
    compounds: list[str] = field(default_factory=list)
    tyre_ages: list[float] = field(default_factory=list)
    pit_laps: list[int] = field(default_factory=list)

    @property
    def total_time(self) -> float:
        return float(sum(self.lap_times))


def simulate_race(
    track: TrackConfig,
    strategy: Strategy,
    scenario: Scenario | None = None,
    *,
    react_to_sc: bool = False,
    sc_window: int = 8,
) -> RaceResult:
    """Simulate a full race with a given strategy.

    Args:
        track: Track configuration.
        strategy: Planned strategy. Stop ``i`` happens at the end of
            ``strategy.pit_laps[i]``.
        scenario: Safety Car laps and lap-time noise. ``None`` gives a clean,
            deterministic race.
        react_to_sc: If ``True``, a planned stop is brought forward when a
            Safety Car is out up to ``sc_window`` laps before it (the classic
            "cheap stop"). Stops are never delayed, because that would require
            knowing the future.
        sc_window: How many laps early a stop may be brought forward.

    Returns:
        A :class:`RaceResult` with the lap-by-lap trace.
    """
    strategy.validate(track)
    scenario = scenario or Scenario()
    result = RaceResult(strategy=strategy)

    stint = 0
    compound = track.compound(strategy.compounds[0])
    age = 0.0
    last_pit = 0

    for lap in range(1, track.laps + 1):
        under_sc = lap in scenario.sc_laps
        t = lap_time(track, compound, age, lap, safety_car=under_sc)
        if not under_sc:
            t += scenario.noise_at(lap)
        result.compounds.append(compound.name)
        result.tyre_ages.append(age)
        age += track.sc_tyre_wear if under_sc else 1.0

        if stint < strategy.stops:
            planned = strategy.pit_laps[stint]
            pit_now = lap == planned
            if (
                react_to_sc
                and under_sc
                and planned - sc_window <= lap < planned
                and lap - last_pit >= track.min_stint
            ):
                pit_now = True
            if pit_now:
                t += track.sc_pit_loss if under_sc else track.pit_loss
                stint += 1
                compound = track.compound(strategy.compounds[stint])
                age = 0.0
                last_pit = lap
                result.pit_laps.append(lap)

        result.lap_times.append(t)

    return result
