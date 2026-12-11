"""Exhaustive search for the fastest strategy in a clean race.

Stint costs are precomputed with cumulative sums, so evaluating every legal
one-stop and two-stop strategy takes a fraction of a second.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .config import TrackConfig
from .laptime import lap_time
from .strategy import Strategy


@dataclass(frozen=True)
class RankedStrategy:
    strategy: Strategy
    total_time: float


class StintTable:
    """``cost(c, start, end)`` = time to run laps ``start..end`` (inclusive) on a new set of ``c``."""

    def __init__(self, track: TrackConfig) -> None:
        self.track = track
        n = track.laps
        self._cum: dict[str, np.ndarray] = {}
        for name, comp in track.compounds.items():
            # times[s, a] = lap time of lap s+1 with tyre age a
            times = np.array([[lap_time(track, comp, a, s + 1) for a in range(n)] for s in range(n)])
            # Stint starting at lap `start` uses ages 0, 1, 2, ...: walk the diagonal.
            cum = np.zeros((n + 1, n + 1))
            for start in range(1, n + 1):
                acc = 0.0
                for end in range(start, n + 1):
                    acc += times[end - 1, end - start]
                    cum[start, end] = acc
            self._cum[name] = cum

    def cost(self, compound: str, start: int, end: int) -> float:
        return float(self._cum[compound.upper()][start, end])

    def race_time(self, strategy: Strategy) -> float:
        bounds = (0, *strategy.pit_laps, self.track.laps)
        total = self.track.pit_loss * strategy.stops
        for comp, a, b in zip(strategy.compounds, bounds, bounds[1:]):
            total += self.cost(comp, a + 1, b)
        return total


def enumerate_strategies(track: TrackConfig, stops: int, min_stint: int | None = None):
    """Yield every legal strategy with ``stops`` pit stops."""
    min_stint = track.min_stint if min_stint is None else min_stint
    names = list(track.compounds)
    for compounds in product(names, repeat=stops + 1):
        if len(set(compounds)) < 2:
            continue
        yield from _pit_combinations(track.laps, compounds, stops, min_stint)


def _pit_combinations(laps: int, compounds, stops: int, min_stint: int, start: int = 0, acc=()):
    if len(acc) == stops:
        if laps - start >= min_stint:
            yield Strategy(tuple(compounds), acc)
        return
    remaining = stops - len(acc)
    for p in range(start + min_stint, laps - min_stint * remaining + 1):
        yield from _pit_combinations(laps, compounds, stops, min_stint, p, (*acc, p))


def rank_strategies(track: TrackConfig, stops: int, top: int | None = None) -> list[RankedStrategy]:
    """All legal ``stops``-stop strategies sorted by clean-race time."""
    table = StintTable(track)
    ranked = sorted(
        (RankedStrategy(s, table.race_time(s)) for s in enumerate_strategies(track, stops)),
        key=lambda r: r.total_time,
    )
    return ranked[:top] if top else ranked


def best_strategy(track: TrackConfig, stops: int) -> RankedStrategy:
    return rank_strategies(track, stops, top=1)[0]


def best_per_compound_sequence(track: TrackConfig, stops: int) -> list[RankedStrategy]:
    """The best pit laps for each compound sequence, fastest first."""
    best: dict[tuple[str, ...], RankedStrategy] = {}
    for r in rank_strategies(track, stops):
        best.setdefault(r.strategy.compounds, r)
    return sorted(best.values(), key=lambda r: r.total_time)
