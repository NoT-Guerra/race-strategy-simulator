"""Fit compound parameters from real lap times (FastF1).

The fitting function works on any :class:`pandas.DataFrame` with FastF1's
column names, so it can be unit-tested without network access. Downloading a
session needs the optional ``fastf1`` dependency::

    pip install -e ".[fastf1]"
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .config import DEFAULT_FUEL_EFFECT_S_PER_KG, DEFAULT_START_FUEL_KG, Compound, TrackConfig

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")


def fuel_corrected(laps: pd.DataFrame, fuel_per_lap: float, fuel_effect: float) -> np.ndarray:
    """Lap times (s) with the effect of the burned fuel added back.

    A car gets faster as it burns fuel; adding ``fuel_effect * fuel_per_lap``
    per completed lap leaves only the tyre effect in the trend.
    """
    seconds = _seconds(laps["LapTime"])
    return seconds + fuel_effect * fuel_per_lap * (laps["LapNumber"].to_numpy(dtype=float) - 1)


def clean_laps(laps: pd.DataFrame, max_delta: float = 1.07) -> pd.DataFrame:
    """Keep representative green-flag laps.

    Drops in/out laps, laps under Safety Car / VSC / yellow flags (FastF1
    ``TrackStatus`` other than ``"1"``), inaccurate laps, wet compounds and
    laps slower than ``max_delta`` times the median.
    """
    df = laps.copy()
    df = df[df["LapTime"].notna() & df["TyreLife"].notna()]
    df = df[df["Compound"].isin(DRY_COMPOUNDS)]
    if "PitInTime" in df:
        df = df[df["PitInTime"].isna()]
    if "PitOutTime" in df:
        df = df[df["PitOutTime"].isna()]
    if "TrackStatus" in df:
        df = df[df["TrackStatus"].astype(str) == "1"]
    if "IsAccurate" in df:
        df = df[df["IsAccurate"].fillna(False).astype(bool)]
    if df.empty:
        return df
    seconds = _seconds(df["LapTime"])
    return df[seconds <= np.median(seconds) * max_delta]


def stint_ids(laps: pd.DataFrame) -> np.ndarray:
    """One id per driver stint.

    Uses FastF1's ``Stint`` column when present; otherwise a new stint starts
    whenever a driver's ``TyreLife`` goes down or the compound changes.
    """
    drivers = laps["Driver"].astype(str).to_numpy()
    if "Stint" in laps:
        stints = laps["Stint"].to_numpy()
        return np.array([f"{d}|{s}" for d, s in zip(drivers, stints)])
    ids = np.empty(len(laps), dtype=object)
    order = laps.sort_values(["Driver", "LapNumber"]).index
    pos = {idx: i for i, idx in enumerate(laps.index)}
    prev: tuple[str, float, str] | None = None
    counter = 0
    for idx in order:
        row = laps.loc[idx]
        key = (str(row["Driver"]), float(row["TyreLife"]), str(row["Compound"]))
        if prev is None or key[0] != prev[0] or key[1] <= prev[1] or key[2] != prev[2]:
            counter += 1
        ids[pos[idx]] = f"{key[0]}|{counter}"
        prev = key
    return ids


def _within_stint_fit(age: np.ndarray, y: np.ndarray, stint: np.ndarray, quadratic: bool):
    """Fixed-effects (within-stint) regression of lap time on tyre age.

    Every stint gets its own intercept (car pace, driver, traffic), and the
    degradation terms are shared by all stints of the compound. Equivalent to
    OLS with one dummy per stint, computed by de-meaning within each stint.
    Returns ``(intercepts_per_stint, coefficients)``.
    """
    cols = [age, age**2] if quadratic else [age]
    x = np.column_stack(cols)
    xd, yd = x.copy(), y.copy()
    means: dict[str, tuple[np.ndarray, float]] = {}
    for sid in np.unique(stint):
        m = stint == sid
        mx, my = x[m].mean(axis=0), float(y[m].mean())
        xd[m] -= mx
        yd[m] -= my
        means[str(sid)] = (mx, my)
    coef, *_ = np.linalg.lstsq(xd, yd, rcond=None)
    intercepts = np.array([my - float(mx @ coef) for mx, my in means.values()])
    return intercepts, coef


def fit_compounds(
    laps: pd.DataFrame,
    *,
    fuel_per_lap: float | None = None,
    fuel_effect: float = DEFAULT_FUEL_EFFECT_S_PER_KG,
    start_fuel: float = DEFAULT_START_FUEL_KG,
    quadratic: bool = False,
    min_laps: int = 10,
    min_stint_laps: int = 4,
) -> tuple[float, dict[str, Compound]]:
    """Fit a degradation curve per compound with stint fixed effects.

    Lap times are fuel-corrected to an empty tank. For each compound, the
    degradation (``b * age (+ c * age^2)``) is estimated *within* driver stints,
    each stint having its own intercept, so faster and slower cars do not bias
    the slope. The compound's pace on a new tyre is the median stint intercept.
    This is the same estimator used by f1-telemetry-analysis to produce
    ``race_params.json``. The fastest compound becomes the base pace and the
    others become offsets.

    Returns:
        ``(base_lap_time, compounds)`` where ``base_lap_time`` is the pace on
        the fastest fresh tyre with an empty tank.
    """
    if fuel_per_lap is None:  # burn the whole load over the race distance
        fuel_per_lap = start_fuel / float(laps["LapNumber"].max())
    df = clean_laps(laps)
    corrected = fuel_corrected(df, fuel_per_lap, fuel_effect)
    # fuel_corrected refers to the start-of-race fuel load; convert to empty tank.
    corrected = corrected - fuel_effect * start_fuel
    stints = stint_ids(df) if not df.empty else np.array([])
    fits: dict[str, tuple[float, np.ndarray]] = {}
    for name in DRY_COMPOUNDS:
        mask = (df["Compound"] == name).to_numpy()
        if mask.sum() < min_laps:
            continue
        sid = stints[mask]
        ids, counts = np.unique(sid, return_counts=True)
        keep = np.isin(sid, ids[counts >= min_stint_laps])
        if keep.sum() < min_laps:
            continue
        age = df.loc[mask, "TyreLife"].to_numpy(dtype=float)[keep]
        intercepts, coef = _within_stint_fit(age, corrected[mask][keep], sid[keep], quadratic)
        fits[name] = (float(np.median(intercepts)), coef)
    if not fits:
        raise ValueError("Not enough clean laps to fit any compound")
    base = min(a for a, _ in fits.values())
    compounds = {
        name: Compound(
            name=name,
            offset=a - base,
            deg_linear=max(0.0, float(coef[0])),
            deg_quadratic=max(0.0, float(coef[1])) if len(coef) > 1 else 0.0,
        )
        for name, (a, coef) in fits.items()
    }
    return float(base), compounds


def calibrate(track: TrackConfig, laps: pd.DataFrame, **kwargs) -> TrackConfig:
    """Return ``track`` with base pace and compounds fitted from ``laps``."""
    base, fitted = fit_compounds(
        laps,
        fuel_per_lap=track.fuel_per_lap,
        fuel_effect=track.fuel_effect,
        start_fuel=track.start_fuel,
        **kwargs,
    )
    compounds = dict(track.compounds)
    for name, comp in fitted.items():
        # Keep the preset's cliff: a single race rarely shows it.
        old = compounds.get(name)
        if old is not None:
            comp = replace(comp, cliff_age=old.cliff_age, cliff_rate=old.cliff_rate)
        compounds[name] = comp
    return replace(track, base_lap_time=base, compounds=compounds)


def load_race_laps(year: int, event: str | int, cache_dir: str | None = None) -> pd.DataFrame:
    """Download the race laps of an event with FastF1."""
    try:
        import fastf1
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError("Install the optional dependency: pip install -e '.[fastf1]'") from exc
    if cache_dir:
        fastf1.Cache.enable_cache(cache_dir)
    session = fastf1.get_session(year, event, "R")
    session.load(telemetry=False, weather=False)
    return session.laps


def _seconds(col) -> np.ndarray:
    if hasattr(col, "dt"):
        return col.dt.total_seconds().to_numpy(dtype=float)
    return col.to_numpy(dtype=float)


def track_from_race_params(params: dict | str | Path, base: TrackConfig | None = None) -> TrackConfig:
    """Build a :class:`TrackConfig` from a ``race_params.json`` file.

    The file is produced by the companion project
    `f1-telemetry-analysis <https://github.com/NoT-Guerra/f1-telemetry-analysis>`_
    and holds, for one race, the fuel-corrected pace of each compound on a new
    tyre (``base_lap_s``), its linear degradation (``deg_s_per_lap``), the
    fuel model and the measured green-flag pit loss.

    Fields that the file does not contain (Safety Car rates, tyre cliffs, noise)
    are taken from ``base``, or from the defaults of :class:`TrackConfig`.
    A missing or ``null`` ``pit_loss_s`` keeps the pit loss of ``base``.
    Compounds whose fit is missing (``NaN``) or non-physical (negative
    degradation) are left out; at least two usable compounds are required.
    """
    if not isinstance(params, dict):
        params = json.loads(Path(params).read_text())
    compounds_in = {
        name: c
        for name, c in params["compounds"].items()
        if math.isfinite(c.get("base_lap_s", math.nan)) and c.get("deg_s_per_lap", -1.0) >= 0
    }
    if len(compounds_in) < 2:
        raise ValueError("race_params needs at least two compounds with a valid fit")
    fastest = min(c["base_lap_s"] for c in compounds_in.values())
    base_compounds = base.compounds if base else {}
    compounds = {}
    for name, c in compounds_in.items():
        name = name.upper()
        old = base_compounds.get(name)
        compounds[name] = Compound(
            name=name,
            offset=float(c["base_lap_s"] - fastest),
            deg_linear=float(c["deg_s_per_lap"]),
            cliff_age=old.cliff_age if old else 1e9,
            cliff_rate=old.cliff_rate if old else 0.0,
        )
    fuel = params.get("fuel_model", {})
    fields = {
        "name": f"{params.get('event', 'Race')} {params.get('year', '')}".strip(),
        "laps": int(params["total_laps"]),
        "base_lap_time": float(fastest),
        "compounds": compounds,
    }
    # pit_loss_s is null when too few representative stops were measured: keep
    # the base (or default) value rather than guessing from the pit-lane time.
    if params.get("pit_loss_s") is not None and math.isfinite(params["pit_loss_s"]):
        fields["pit_loss"] = float(params["pit_loss_s"])
    if "start_fuel_kg" in fuel:
        fields["start_fuel"] = float(fuel["start_fuel_kg"])
        fields["fuel_per_lap"] = float(fuel["start_fuel_kg"]) / int(params["total_laps"])
    if "seconds_per_kg" in fuel:
        fields["fuel_effect"] = float(fuel["seconds_per_kg"])
    return replace(base, **fields) if base else TrackConfig(**fields)
