import numpy as np
import pytest

from racesim.race import Scenario, sample_safety_cars, simulate_race
from racesim.strategy import Strategy


def test_strategy_label_and_stints(track):
    s = Strategy(("soft", "medium", "hard"), (5, 12))
    assert s.compounds == ("SOFT", "MEDIUM", "HARD")
    assert s.label == "S-M-H (5, 12)"
    assert s.stint_lengths(track.laps) == [5, 7, 8]


@pytest.mark.parametrize(
    "compounds, pit_laps",
    [
        (("SOFT", "SOFT"), (10,)),  # one compound only
        (("SOFT", "HARD"), (20,)),  # stop on the last lap
        (("SOFT", "HARD"), (0,)),  # stop before the start
        (("SOFT", "WET"), (10,)),  # unknown compound
    ],
)
def test_illegal_strategies(track, compounds, pit_laps):
    assert not Strategy(compounds, pit_laps).is_valid(track)


def test_malformed_strategies():
    with pytest.raises(ValueError):
        Strategy(("SOFT", "HARD"), ())
    with pytest.raises(ValueError):
        Strategy(("SOFT", "HARD", "MEDIUM"), (10, 8))


def test_clean_race_is_deterministic_and_adds_pit_loss(track):
    s = Strategy(("SOFT", "HARD"), (8,))
    a, b = simulate_race(track, s), simulate_race(track, s)
    assert a.total_time == b.total_time
    assert len(a.lap_times) == track.laps
    assert a.pit_laps == [8]
    assert a.compounds[7] == "SOFT" and a.compounds[8] == "HARD"
    assert a.tyre_ages[8] == 0.0
    # The in-lap carries the pit loss.
    assert a.lap_times[7] - a.lap_times[6] > track.pit_loss - 1


def test_safety_car_laps_are_slow_and_cheapen_the_stop(track):
    s = Strategy(("SOFT", "HARD"), (8,))
    sc = Scenario(sc_laps=frozenset({8, 9}))
    r = simulate_race(track, s, sc)
    assert r.lap_times[8] == pytest.approx(track.base_lap_time * track.sc_lap_factor)
    green = simulate_race(track, s)
    in_lap_green = green.lap_times[7] - track.pit_loss
    assert r.lap_times[7] == pytest.approx(track.base_lap_time * track.sc_lap_factor + track.sc_pit_loss)
    assert in_lap_green < r.lap_times[7]


def test_reacting_to_safety_car_brings_the_stop_forward(track):
    s = Strategy(("SOFT", "HARD"), (12,))
    sc = Scenario(sc_laps=frozenset({7, 8}))
    passive = simulate_race(track, s, sc, react_to_sc=False)
    reactive = simulate_race(track, s, sc, react_to_sc=True, sc_window=6)
    assert passive.pit_laps == [12]
    assert reactive.pit_laps == [7]
    assert reactive.total_time < passive.total_time


def test_no_reaction_outside_the_window(track):
    s = Strategy(("SOFT", "HARD"), (15,))
    sc = Scenario(sc_laps=frozenset({4}))
    assert simulate_race(track, s, sc, react_to_sc=True, sc_window=5).pit_laps == [15]


def test_safety_car_sampling(track):
    rng = np.random.default_rng(0)
    never = track.with_overrides(sc_probability=0.0)
    always = track.with_overrides(sc_probability=1.0)
    assert sample_safety_cars(never, rng) == frozenset()
    laps = sample_safety_cars(always, rng)
    assert laps and min(laps) == 2 and max(laps) < track.laps


def test_scenario_noise_changes_race_time(track):
    s = Strategy(("SOFT", "HARD"), (8,))
    sc = Scenario.sample(track.with_overrides(sc_probability=0.0), np.random.default_rng(1))
    assert simulate_race(track, s, sc).total_time != simulate_race(track, s).total_time
