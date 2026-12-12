"""Track and tyre compound parameters.

All values are expressed in seconds, laps and kilograms. The presets are
plausible, illustrative numbers in the range of recent Formula 1 seasons; they
are not official data. Use :mod:`racesim.calibration` to fit them from real
FastF1 timing data.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Compound:
    """Performance model of a single tyre compound.

    The time lost to degradation after ``age`` laps on the tyre is::

        deg_linear * age + deg_quadratic * age**2 + cliff_rate * max(0, age - cliff_age)**2

    Attributes:
        name: Compound name, e.g. ``"SOFT"``.
        offset: Pace delta of a fresh tyre relative to the fastest compound (s).
        deg_linear: Linear degradation term (s/lap).
        deg_quadratic: Quadratic degradation term (s/lap^2).
        cliff_age: Tyre age after which performance falls off a cliff (laps).
        cliff_rate: Severity of the cliff (s/lap^2 beyond ``cliff_age``).
    """

    name: str
    offset: float
    deg_linear: float
    deg_quadratic: float = 0.0
    cliff_age: float = 1e9
    cliff_rate: float = 0.0

    @property
    def short(self) -> str:
        """One-letter abbreviation used in strategy labels (S, M, H)."""
        return self.name[0].upper()

    def degradation(self, age: float) -> float:
        """Time lost (s) after ``age`` laps on this tyre."""
        over = max(0.0, age - self.cliff_age)
        return self.deg_linear * age + self.deg_quadratic * age * age + self.cliff_rate * over * over


# Fuel model shared with the companion project f1-telemetry-analysis (FuelModel), so
# that lap times fuel-corrected there and simulated here use the same assumptions:
# ~100 kg at the start (cars could carry up to 110 kg until 2025) and ~0.03 s of lap
# time per kg. From 2026 the presets use ~70 kg, as the regulations limit fuel energy.
DEFAULT_START_FUEL_KG = 100.0
DEFAULT_FUEL_EFFECT_S_PER_KG = 0.03


@dataclass(frozen=True)
class TrackConfig:
    """Everything the simulator needs to know about a race.

    Attributes:
        name: Human readable name.
        laps: Race distance in laps.
        base_lap_time: Lap time (s) on the fastest fresh tyre with an empty tank.
        compounds: Available dry compounds, keyed by name.
        start_fuel: Fuel load at the start (kg).
        fuel_per_lap: Fuel burned per lap (kg). ``0`` (default) burns ``start_fuel``
            evenly over the race distance.
        fuel_effect: Lap time penalty per kg of fuel (s/kg).
        pit_loss: Time lost by a green-flag pit stop (s), including the stop itself.
        fuel_wear: Extra tyre degradation with a full tank, as a fraction
            (0.3 = degradation is 30% higher at the start than with an empty tank).
        sc_pit_loss: Time lost by a pit stop under Safety Car (s).
        sc_probability: Probability that a Safety Car is deployed on any given lap.
        sc_min_laps / sc_max_laps: Length of a Safety Car period (laps).
        sc_lap_factor: Lap time under Safety Car as a multiple of ``base_lap_time``.
        sc_tyre_wear: Tyre ageing per lap under Safety Car (1.0 = normal lap).
        lap_noise: Standard deviation of the random lap-to-lap variation (s).
        min_stint: Shortest stint the optimiser will consider (laps).
    """

    name: str
    laps: int
    base_lap_time: float
    compounds: dict[str, Compound] = field(default_factory=dict)
    start_fuel: float = DEFAULT_START_FUEL_KG
    fuel_per_lap: float = 0.0
    fuel_effect: float = DEFAULT_FUEL_EFFECT_S_PER_KG
    fuel_wear: float = 0.3
    pit_loss: float = 22.0
    sc_pit_loss: float = 11.0
    sc_probability: float = 0.012
    sc_min_laps: int = 3
    sc_max_laps: int = 6
    sc_lap_factor: float = 1.4
    sc_tyre_wear: float = 0.4
    lap_noise: float = 0.25
    min_stint: int = 8

    def __post_init__(self) -> None:
        if self.fuel_per_lap <= 0 and self.laps > 0:
            # frozen dataclass: set the derived default once, at construction
            object.__setattr__(self, "fuel_per_lap", self.start_fuel / self.laps)

    def compound(self, name: str) -> Compound:
        try:
            return self.compounds[name.upper()]
        except KeyError as exc:
            known = ", ".join(self.compounds)
            raise KeyError(f"Unknown compound {name!r}; available: {known}") from exc

    def fuel_at(self, lap: int) -> float:
        """Fuel mass (kg) at the start of ``lap`` (1-indexed)."""
        return max(0.0, self.start_fuel - self.fuel_per_lap * (lap - 1))

    def wear_multiplier(self, lap: int) -> float:
        """Degradation multiplier due to the fuel load at ``lap``."""
        if self.start_fuel <= 0:
            return 1.0
        return 1.0 + self.fuel_wear * self.fuel_at(lap) / self.start_fuel

    def with_overrides(self, **kwargs) -> TrackConfig:
        """Return a copy of this config with some fields replaced."""
        return replace(self, **kwargs)


def _standard_compounds(scale: float = 1.0) -> dict[str, Compound]:
    """C3/C4/C5-like compounds. ``scale`` multiplies all degradation terms."""
    return {
        "SOFT": Compound("SOFT", 0.0, 0.085 * scale, 0.0016 * scale, cliff_age=18, cliff_rate=0.05),
        "MEDIUM": Compound("MEDIUM", 0.55, 0.050 * scale, 0.0009 * scale, cliff_age=30, cliff_rate=0.04),
        "HARD": Compound("HARD", 1.0, 0.030 * scale, 0.0005 * scale, cliff_age=42, cliff_rate=0.03),
    }


PRESETS: dict[str, TrackConfig] = {
    # High-degradation, abrasive surface: two stops are competitive.
    "bahrain": TrackConfig(
        name="Bahrain",
        laps=57,
        base_lap_time=93.0,
        compounds=_standard_compounds(scale=1.35),
        pit_loss=23.0,
        sc_pit_loss=12.0,
        sc_probability=0.010,
    ),
    # Low-degradation power circuit: a one-stop is the default.
    "monza": TrackConfig(
        name="Monza",
        laps=53,
        base_lap_time=82.5,
        compounds=_standard_compounds(scale=0.8),
        pit_loss=24.0,
        sc_pit_loss=12.5,
        sc_probability=0.010,
    ),
    # Medium degradation, frequent Safety Cars.
    "silverstone": TrackConfig(
        name="Silverstone",
        laps=52,
        base_lap_time=89.0,
        compounds=_standard_compounds(scale=1.1),
        pit_loss=20.5,
        sc_pit_loss=10.5,
        sc_probability=0.014,
    ),
    # Measured from the real 2022 Bahrain Grand Prix with FastF1 in the companion
    # project f1-telemetry-analysis (docs/figures/race_params.json): fuel-corrected
    # pace and linear degradation per compound, green-flag pit loss. Safety Car
    # rate and tyre cliffs are not measurable from one race and keep the defaults.
    "bahrain2022": TrackConfig(
        name="Bahrain 2022 (measured)",
        laps=57,
        base_lap_time=95.585,
        compounds={
            "SOFT": Compound("SOFT", 0.0, 0.1794, cliff_age=18, cliff_rate=0.05),
            "MEDIUM": Compound("MEDIUM", 0.92, 0.129, cliff_age=30, cliff_rate=0.04),
            "HARD": Compound("HARD", 0.88, 0.1424, cliff_age=42, cliff_rate=0.03),
        },
        start_fuel=DEFAULT_START_FUEL_KG,
        fuel_wear=0.0,
        pit_loss=23.1,
        sc_pit_loss=11.5,
        sc_probability=0.010,
    ),
    # Measured from the 2026 Belgian Grand Prix (new 2026 cars, 70 kg start fuel),
    # data/belgium2026_race_params.json. Chosen among the 2026 races because all
    # three compounds have a fit with physical ordering (soft > medium > hard
    # degradation) and a green-flag pit loss. The soft's pace rests on 6 stints only.
    "belgium2026": TrackConfig(
        name="Belgium 2026 (measured)",
        laps=44,
        base_lap_time=110.099,
        compounds={
            "SOFT": Compound("SOFT", 2.176, 0.0778, cliff_age=18, cliff_rate=0.05),
            "MEDIUM": Compound("MEDIUM", 0.0, 0.0504, cliff_age=30, cliff_rate=0.04),
            "HARD": Compound("HARD", 0.621, 0.0335, cliff_age=42, cliff_rate=0.03),
        },
        start_fuel=70.0,
        fuel_wear=0.0,
        pit_loss=21.8,
        sc_pit_loss=10.5,
        sc_probability=0.014,
    ),
}


def get_track(name: str) -> TrackConfig:
    """Return a preset track configuration by (case-insensitive) name."""
    try:
        return PRESETS[name.lower()]
    except KeyError as exc:
        raise KeyError(f"Unknown track {name!r}; presets: {', '.join(PRESETS)}") from exc
