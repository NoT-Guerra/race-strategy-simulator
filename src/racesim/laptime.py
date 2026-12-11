"""Deterministic lap-time model."""

from __future__ import annotations

from .config import Compound, TrackConfig


def lap_time(
    track: TrackConfig,
    compound: Compound,
    tyre_age: float,
    lap: int,
    *,
    safety_car: bool = False,
) -> float:
    """Expected lap time (s) for ``lap`` (1-indexed) on a tyre ``tyre_age`` laps old.

    Green-flag laps are modelled as::

        base_lap_time + compound.offset
        + compound.degradation(tyre_age) * wear_multiplier(lap)
        + fuel_effect * fuel(lap)

    The wear multiplier makes tyres degrade faster with a heavy car, which is
    why harder compounds are often preferred for the opening stint.

    Under Safety Car every car is limited by the delta time, so the lap time is
    a fixed multiple of the base lap time and tyre/fuel effects are hidden.
    Random variation and pit-stop losses are added by the race simulator.
    """
    if safety_car:
        return track.base_lap_time * track.sc_lap_factor
    return (
        track.base_lap_time
        + compound.offset
        + compound.degradation(tyre_age) * track.wear_multiplier(lap)
        + track.fuel_effect * track.fuel_at(lap)
    )
