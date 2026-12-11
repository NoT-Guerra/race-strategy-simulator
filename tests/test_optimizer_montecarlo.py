import itertools

import numpy as np
import pytest

from racesim.config import get_track
from racesim.montecarlo import run_monte_carlo
from racesim.optimizer import StintTable, best_per_compound_sequence, enumerate_strategies, rank_strategies
from racesim.race import simulate_race
from racesim.strategy import Strategy


def test_stint_table_matches_simulator(track):
    table = StintTable(track)
    for s in itertools.islice(enumerate_strategies(track, 2), 0, None, 37):
        assert table.race_time(s) == pytest.approx(simulate_race(track, s).total_time)


def test_enumeration_is_legal_and_respects_min_stint(track):
    strategies = list(enumerate_strategies(track, 1))
    assert strategies
    for s in strategies:
        assert s.is_valid(track)
        assert min(s.stint_lengths(track.laps)) >= track.min_stint


def test_ranking_is_sorted_and_best_is_optimal(track):
    ranked = rank_strategies(track, 1)
    times = [r.total_time for r in ranked]
    assert times == sorted(times)
    brute = min(simulate_race(track, s).total_time for s in enumerate_strategies(track, 1))
    assert ranked[0].total_time == pytest.approx(brute)


def test_best_per_sequence_has_unique_sequences(track):
    best = best_per_compound_sequence(track, 2)
    sequences = [r.strategy.compounds for r in best]
    assert len(sequences) == len(set(sequences))


def test_presets_behave_as_expected():
    # Low-degradation Monza favours one stop, abrasive Bahrain favours two.
    monza, bahrain = get_track("monza"), get_track("bahrain")
    assert rank_strategies(monza, 1, top=1)[0].total_time < rank_strategies(monza, 2, top=1)[0].total_time
    assert rank_strategies(bahrain, 2, top=1)[0].total_time < rank_strategies(bahrain, 1, top=1)[0].total_time


def test_monte_carlo_is_reproducible(track):
    strategies = [Strategy(("SOFT", "HARD"), (8,)), Strategy(("SOFT", "MEDIUM", "SOFT"), (6, 14))]
    a = run_monte_carlo(track, strategies, 50, seed=3)
    b = run_monte_carlo(track, strategies, 50, seed=3)
    np.testing.assert_array_equal(a.times, b.times)
    stats = a.summary()
    assert sum(s.win_rate for s in stats) == pytest.approx(1.0)
    assert all(s.p10 <= s.p50 <= s.p90 for s in stats)
    assert "S-H (8)" in a.format_table()


def test_safety_cars_slow_the_race_down(track):
    s = [Strategy(("SOFT", "HARD"), (8,))]
    calm = run_monte_carlo(track.with_overrides(sc_probability=0.0), s, 50, seed=0)
    busy = run_monte_carlo(track.with_overrides(sc_probability=0.2), s, 50, seed=0)
    assert busy.times.mean() > calm.times.mean()
    assert (calm.sc_counts == 0).all()
