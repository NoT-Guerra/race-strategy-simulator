import pytest

from racesim.config import Compound, TrackConfig, get_track
from racesim.laptime import lap_time


def test_degradation_grows_with_age():
    c = Compound("SOFT", 0.0, 0.1, 0.01, cliff_age=10, cliff_rate=0.5)
    values = [c.degradation(a) for a in range(20)]
    assert values[0] == 0.0
    assert all(b > a for a, b in zip(values, values[1:]))
    # The cliff adds a much steeper loss after cliff_age.
    assert values[15] - values[14] > 5 * (values[5] - values[4])


def test_fresh_tyre_lap_is_base_plus_offset_plus_fuel(track):
    medium = track.compound("MEDIUM")
    expected = track.base_lap_time + medium.offset + track.fuel_effect * track.start_fuel
    assert lap_time(track, medium, 0, 1) == pytest.approx(expected)


def test_lap_gets_faster_as_fuel_burns(track):
    soft = track.compound("SOFT")
    assert lap_time(track, soft, 0, 10) < lap_time(track, soft, 0, 1)


def test_heavy_car_wears_tyres_more(track):
    soft = track.compound("SOFT")
    loss_heavy = lap_time(track, soft, 5, 1) - lap_time(track, soft, 0, 1)
    loss_light = lap_time(track, soft, 5, 20) - lap_time(track, soft, 0, 20)
    assert loss_heavy > loss_light


def test_safety_car_lap_is_fixed(track):
    t1 = lap_time(track, track.compound("SOFT"), 0, 1, safety_car=True)
    t2 = lap_time(track, track.compound("HARD"), 15, 12, safety_car=True)
    assert t1 == t2 == pytest.approx(track.base_lap_time * track.sc_lap_factor)


def test_softer_is_faster_when_fresh_but_degrades_faster():
    track = get_track("bahrain")
    soft, hard = track.compound("SOFT"), track.compound("HARD")
    assert lap_time(track, soft, 0, 30) < lap_time(track, hard, 0, 30)
    assert soft.degradation(20) > hard.degradation(20)


def test_unknown_names_raise():
    with pytest.raises(KeyError):
        get_track("nowhere")
    with pytest.raises(KeyError):
        get_track("monza").compound("ULTRA")


def test_default_fuel_model_matches_f1_telemetry_analysis():
    # Same defaults as FuelModel in f1-telemetry-analysis: 100 kg, 0.03 s/kg,
    # the whole load burned evenly over the race.
    t = TrackConfig(name="x", laps=50, base_lap_time=90.0)
    assert (t.start_fuel, t.fuel_effect) == (100.0, 0.03)
    assert t.fuel_per_lap == 2.0
    assert t.fuel_at(1) == 100.0 and t.fuel_at(51) == 0.0
    assert get_track("belgium2026").fuel_per_lap == 70.0 / 44
