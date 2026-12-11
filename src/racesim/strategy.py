"""Pit-stop strategies."""

from __future__ import annotations

from dataclasses import dataclass

from .config import TrackConfig


@dataclass(frozen=True)
class Strategy:
    """A sequence of stints.

    Attributes:
        compounds: Compound used in each stint, e.g. ``("MEDIUM", "HARD")``.
        pit_laps: Lap at the end of which each stop happens. Must be strictly
            increasing and have ``len(compounds) - 1`` entries.
    """

    compounds: tuple[str, ...]
    pit_laps: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "compounds", tuple(c.upper() for c in self.compounds))
        object.__setattr__(self, "pit_laps", tuple(int(p) for p in self.pit_laps))
        if len(self.compounds) != len(self.pit_laps) + 1:
            raise ValueError("A strategy needs exactly one more stint than pit stops")
        if any(b <= a for a, b in zip(self.pit_laps, self.pit_laps[1:])):
            raise ValueError("Pit laps must be strictly increasing")

    @property
    def stops(self) -> int:
        return len(self.pit_laps)

    @property
    def label(self) -> str:
        """Compact label such as ``M-H (22)`` or ``S-M-H (14, 35)``."""
        seq = "-".join(c[0] for c in self.compounds)
        laps = ", ".join(str(p) for p in self.pit_laps)
        return f"{seq} ({laps})" if laps else seq

    def stint_lengths(self, total_laps: int) -> list[int]:
        bounds = (0, *self.pit_laps, total_laps)
        return [b - a for a, b in zip(bounds, bounds[1:])]

    def validate(self, track: TrackConfig) -> None:
        """Raise ``ValueError`` if the strategy is not legal for ``track``.

        Checks that every compound exists, every stop happens during the race
        and that at least two different dry compounds are used, as required by
        the sporting regulations.
        """
        for c in self.compounds:
            track.compound(c)
        if self.pit_laps and not (1 <= self.pit_laps[0] and self.pit_laps[-1] < track.laps):
            raise ValueError(f"Pit laps must be between 1 and {track.laps - 1}")
        if len(set(self.compounds)) < 2:
            raise ValueError("At least two different dry compounds must be used")

    def is_valid(self, track: TrackConfig) -> bool:
        try:
            self.validate(track)
        except (ValueError, KeyError):
            return False
        return True
