"""Monte Carlo comparison of strategies under random Safety Cars."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .config import TrackConfig
from .race import Scenario, simulate_race
from .strategy import Strategy


@dataclass(frozen=True)
class StrategyStats:
    label: str
    mean: float
    std: float
    p10: float
    p50: float
    p90: float
    win_rate: float


@dataclass
class MonteCarloResult:
    strategies: list[Strategy]
    times: np.ndarray  # shape (n_sims, n_strategies)
    sc_counts: np.ndarray  # number of Safety Car laps in each simulation

    def summary(self) -> list[StrategyStats]:
        winners = np.argmin(self.times, axis=1)
        stats = []
        for i, s in enumerate(self.strategies):
            col = self.times[:, i]
            p10, p50, p90 = np.percentile(col, [10, 50, 90])
            stats.append(
                StrategyStats(
                    label=s.label,
                    mean=float(col.mean()),
                    std=float(col.std()),
                    p10=float(p10),
                    p50=float(p50),
                    p90=float(p90),
                    win_rate=float(np.mean(winners == i)),
                )
            )
        return stats

    def format_table(self) -> str:
        rows = self.summary()
        best = min(r.mean for r in rows)
        lines = [f"{'strategy':<22}{'mean':>10}{'Δ best':>9}{'std':>7}{'p10':>10}{'p90':>10}{'wins':>8}"]
        for r in sorted(rows, key=lambda r: r.mean):
            lines.append(
                f"{r.label:<22}{_fmt(r.mean):>10}{r.mean - best:>+9.2f}{r.std:>7.2f}"
                f"{_fmt(r.p10):>10}{_fmt(r.p90):>10}{r.win_rate:>8.1%}"
            )
        return "\n".join(lines)


def _fmt(seconds: float) -> str:
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:04.1f}"


def run_monte_carlo(
    track: TrackConfig,
    strategies: Sequence[Strategy],
    n_sims: int = 2000,
    *,
    seed: int | None = 0,
    react_to_sc: bool = True,
) -> MonteCarloResult:
    """Race every strategy on the same ``n_sims`` random scenarios."""
    for s in strategies:
        s.validate(track)
    rng = np.random.default_rng(seed)
    times = np.empty((n_sims, len(strategies)))
    sc_counts = np.empty(n_sims, dtype=int)
    for i in range(n_sims):
        scenario = Scenario.sample(track, rng)
        sc_counts[i] = len(scenario.sc_laps)
        for j, s in enumerate(strategies):
            times[i, j] = simulate_race(track, s, scenario, react_to_sc=react_to_sc).total_time
    return MonteCarloResult(list(strategies), times, sc_counts)
