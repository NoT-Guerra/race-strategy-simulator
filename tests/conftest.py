import pytest

from racesim.config import Compound, TrackConfig


@pytest.fixture
def track() -> TrackConfig:
    """A short, simple race that keeps the tests fast."""
    return TrackConfig(
        name="Test",
        laps=20,
        base_lap_time=90.0,
        compounds={
            "SOFT": Compound("SOFT", 0.0, 0.20, 0.005),
            "MEDIUM": Compound("MEDIUM", 0.5, 0.10, 0.002),
            "HARD": Compound("HARD", 1.0, 0.05, 0.001),
        },
        start_fuel=40.0,
        fuel_per_lap=2.0,
        pit_loss=20.0,
        sc_pit_loss=10.0,
        min_stint=3,
    )
