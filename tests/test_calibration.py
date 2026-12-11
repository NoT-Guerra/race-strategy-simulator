import numpy as np
import pandas as pd
import pytest

from racesim.calibration import calibrate, clean_laps, fit_compounds
from racesim.config import Compound, TrackConfig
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
    assert fitted_best.strategy.compounds == true_best.strategy.compounds
    assert abs(fitted_best.strategy.pit_laps[0] - true_best.strategy.pit_laps[0]) <= 2
    assert simulate_race(linear_track, fitted_best.strategy).total_time == pytest.approx(
        true_best.total_time, abs=1.0
    )


def test_fit_fails_without_data(linear_track):
    laps = synthetic_laps(linear_track).iloc[:0]
    with pytest.raises(ValueError):
        fit_compounds(laps)
