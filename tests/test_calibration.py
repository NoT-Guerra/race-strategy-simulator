import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from racesim.calibration import (
    calibrate,
    clean_laps,
    fit_compounds,
    fuel_corrected,
    track_from_race_params,
)
from racesim.config import Compound, TrackConfig, get_track
from racesim.laptime import lap_time
from racesim.optimizer import best_strategy
from racesim.race import simulate_race


@pytest.fixture
def linear_track() -> TrackConfig:
    return TrackConfig(
        name="Synthetic",
        laps=50,
        base_lap_time=95.0,
        compounds={
            "SOFT": Compound("SOFT", 0.0, 0.12),
            "MEDIUM": Compound("MEDIUM", 0.6, 0.07),
            "HARD": Compound("HARD", 1.1, 0.04),
        },
        fuel_wear=0.0,
    )


def synthetic_laps(track: TrackConfig, noise: float = 0.05) -> pd.DataFrame:
    """FastF1-shaped laps for 6 drivers on different strategies."""
    rng = np.random.default_rng(0)
    rows = []
    plans = [("SOFT", "HARD", 15), ("MEDIUM", "HARD", 22), ("HARD", "MEDIUM", 28)] * 2
    for driver, (c1, c2, pit) in enumerate(plans):
        for lap in range(1, track.laps + 1):
            comp = c1 if lap <= pit else c2
            age = lap - 1 if lap <= pit else lap - pit - 1
            t = lap_time(track, track.compound(comp), age, lap) + rng.normal(0, noise)
            rows.append(
                {
                    "Driver": str(driver),
                    "LapNumber": lap,
                    "LapTime": pd.Timedelta(seconds=t),
                    "Compound": comp,
                    "TyreLife": float(age + 1),
                    "TrackStatus": "4" if lap in (30, 31) else "1",
                    "PitInTime": pd.NaT,
                    "PitOutTime": pd.NaT,
                    "IsAccurate": True,
                }
            )
    return pd.DataFrame(rows)


def test_clean_laps_filters_safety_car_and_wet(linear_track):
    laps = synthetic_laps(linear_track)
    laps.loc[0, "Compound"] = "INTERMEDIATE"
    cleaned = clean_laps(laps)
    assert "INTERMEDIATE" not in set(cleaned["Compound"])
    assert not cleaned["LapNumber"].isin([30, 31]).any()


def test_fit_recovers_parameters(linear_track):
    base, fitted = fit_compounds(
        synthetic_laps(linear_track),
        fuel_per_lap=linear_track.fuel_per_lap,
        fuel_effect=linear_track.fuel_effect,
        start_fuel=linear_track.start_fuel,
    )
    # TyreLife is 1-based in FastF1, so the fitted intercept includes one lap of wear.
    soft = linear_track.compound("SOFT")
    assert base == pytest.approx(linear_track.base_lap_time - soft.deg_linear, abs=0.1)
    for name, true in linear_track.compounds.items():
        assert fitted[name].deg_linear == pytest.approx(true.deg_linear, abs=0.01)
    assert fitted["HARD"].offset > fitted["MEDIUM"].offset > fitted["SOFT"].offset


def test_calibrated_track_predicts_similar_strategy(linear_track):
    calibrated = calibrate(linear_track, synthetic_laps(linear_track))
    true_best = best_strategy(linear_track, 1)
    fitted_best = best_strategy(calibrated, 1)
    # With linear wear and no fuel-wear coupling, S-M and M-S mirrored at the same
    # stint lengths are exact ties, so compare compounds and stint lengths as sets.
    true_s, fit_s = true_best.strategy, fitted_best.strategy
    assert sorted(fit_s.compounds) == sorted(true_s.compounds)
    stints = lambda s: sorted([s.pit_laps[0], linear_track.laps - s.pit_laps[0]])  # noqa: E731
    assert all(abs(a - b) <= 2 for a, b in zip(stints(fit_s), stints(true_s)))
    assert simulate_race(linear_track, fitted_best.strategy).total_time == pytest.approx(
        true_best.total_time, abs=1.0
    )


def test_fit_fails_without_data(linear_track):
    laps = synthetic_laps(linear_track).iloc[:0]
    with pytest.raises(ValueError):
        fit_compounds(laps)


DATA = Path(__file__).resolve().parents[1] / "data" / "bahrain2022_race_params.json"


def test_race_params_file_matches_preset():
    loaded = track_from_race_params(DATA, base=get_track("bahrain2022"))
    preset = get_track("bahrain2022")
    assert loaded.laps == preset.laps == 57
    assert loaded.base_lap_time == pytest.approx(preset.base_lap_time)
    assert loaded.pit_loss == pytest.approx(preset.pit_loss)
    assert loaded.fuel_effect == pytest.approx(preset.fuel_effect)
    for name, comp in preset.compounds.items():
        assert loaded.compounds[name].offset == pytest.approx(comp.offset, abs=1e-9)
        assert loaded.compounds[name].deg_linear == pytest.approx(comp.deg_linear)
        assert loaded.compounds[name].cliff_age == comp.cliff_age


def test_race_params_without_base_uses_defaults():
    track = track_from_race_params(json.loads(DATA.read_text()))
    assert track.name == "Bahrain Grand Prix 2022"
    assert track.compounds["SOFT"].offset == 0.0
    assert track.compounds["MEDIUM"].cliff_rate == 0.0
    assert best_strategy(track, 1).strategy.is_valid(track)


def test_2026_params_file_matches_preset():
    path = DATA.with_name("belgium2026_race_params.json")
    loaded = track_from_race_params(path, base=get_track("belgium2026"))
    preset = get_track("belgium2026")
    assert loaded.start_fuel == pytest.approx(70.0)
    assert loaded.pit_loss == pytest.approx(preset.pit_loss)
    for name, comp in preset.compounds.items():
        assert loaded.compounds[name].offset == pytest.approx(comp.offset, abs=1e-6)
        assert loaded.compounds[name].deg_linear == pytest.approx(comp.deg_linear)


def test_unusable_compounds_are_skipped():
    params = json.loads(DATA.read_text())
    params["compounds"]["SOFT"]["base_lap_s"] = float("nan")
    params["compounds"]["HARD"]["deg_s_per_lap"] = -0.02
    with pytest.raises(ValueError):
        track_from_race_params(params)
    params["compounds"]["HARD"]["deg_s_per_lap"] = 0.05
    track = track_from_race_params(params)
    assert set(track.compounds) == {"MEDIUM", "HARD"}


def test_null_pit_loss_keeps_base_value():
    params = json.loads(DATA.read_text())
    params["pit_loss_s"] = None
    base = get_track("bahrain")
    assert track_from_race_params(params, base=base).pit_loss == base.pit_loss


def test_stint_fixed_effects_remove_car_pace_bias(linear_track):
    """Slow cars on long stints must not inflate the degradation estimate.

    Fast cars (offset 0) stop early, slow cars (+1.5 s) run their tyres much
    longer, so old tyres are mostly seen on slow cars. A pooled fit mixes car
    pace with tyre wear; the within-stint fit does not.
    """
    rng = np.random.default_rng(1)
    medium = linear_track.compound("MEDIUM")
    rows = []
    for driver in range(10):
        pace, pit = (0.0, 15) if driver < 5 else (1.5, 35)
        for lap in range(1, pit + 1):
            t = lap_time(linear_track, medium, lap - 1, lap) + pace + rng.normal(0, 0.05)
            rows.append(
                {
                    "Driver": str(driver),
                    "LapNumber": lap,
                    "LapTime": pd.Timedelta(seconds=t),
                    "Compound": "MEDIUM",
                    "TyreLife": float(lap),
                    "TrackStatus": "1",
                    "IsAccurate": True,
                }
            )
    laps = pd.DataFrame(rows)
    _, fitted = fit_compounds(
        laps,
        fuel_per_lap=linear_track.fuel_per_lap,
        fuel_effect=linear_track.fuel_effect,
        start_fuel=linear_track.start_fuel,
    )
    assert fitted["MEDIUM"].deg_linear == pytest.approx(medium.deg_linear, abs=0.005)
    # The pooled fit this replaces is clearly biased on the same data.
    corrected = fuel_corrected(laps, linear_track.fuel_per_lap, linear_track.fuel_effect)
    pooled_slope = np.polyfit(laps["TyreLife"].to_numpy(dtype=float), corrected, 1)[0]
    assert pooled_slope > medium.deg_linear + 0.03
