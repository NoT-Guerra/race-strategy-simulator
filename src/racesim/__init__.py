"""racesim: a Formula 1 race strategy simulator."""

from .config import PRESETS, Compound, TrackConfig, get_track
from .montecarlo import MonteCarloResult, run_monte_carlo
from .optimizer import best_strategy, rank_strategies
from .race import RaceResult, Scenario, simulate_race
from .strategy import Strategy

__all__ = [
    "PRESETS",
    "Compound",
    "MonteCarloResult",
    "RaceResult",
    "Scenario",
    "Strategy",
    "TrackConfig",
    "best_strategy",
    "get_track",
    "rank_strategies",
    "run_monte_carlo",
    "simulate_race",
]

__version__ = "0.1.0"
