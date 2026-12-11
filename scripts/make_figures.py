"""Regenerate the figures in docs/figures (used by the README).

pip install -e ".[plots]"
python scripts/make_figures.py [--episodes 250000]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from racesim import Scenario, get_track, run_monte_carlo, simulate_race  # noqa: E402
from racesim.optimizer import StintTable, best_per_compound_sequence, best_strategy  # noqa: E402
from racesim.rl import PitStopEnv, QLearningAgent  # noqa: E402
from racesim.strategy import Strategy  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COMPOUND_COLORS = {"SOFT": ORANGE, "MEDIUM": BLUE, "HARD": AQUA}

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "font.size": 10,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "lines.linewidth": 2,
        "legend.frameon": False,
    }
)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def label_end(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.plot([x], [y], "o", color=color, markersize=5)


def fig_degradation(track):
    fig, ax = plt.subplots(figsize=(7, 4))
    ages = np.arange(0, 41)
    for name, comp in track.compounds.items():
        loss = [comp.offset + comp.degradation(a) for a in ages]
        ax.plot(ages, loss, color=COMPOUND_COLORS[name], label=name.title())
    ax.legend(loc="upper left")
    ax.set_ylim(0, 8)
    ax.set_xlim(0, 40)
    ax.set_xlabel("Tyre age (laps)")
    ax.set_ylabel("Time lost vs fresh soft (s/lap)")
    ax.set_title(f"Tyre model, {track.name} preset (empty tank)")
    save(fig, "tyre_model.png")


def fig_pit_window(track):
    table = StintTable(track)
    fig, ax = plt.subplots(figsize=(7, 4))
    sequences = [("MEDIUM", "HARD"), ("HARD", "MEDIUM"), ("SOFT", "HARD")]
    best = best_strategy(track, 1).total_time
    for seq in sequences:
        laps = np.arange(track.min_stint, track.laps - track.min_stint + 1)
        times = np.array([table.race_time(Strategy(seq, (p,))) for p in laps]) - best
        color = COMPOUND_COLORS[seq[0]]
        i = int(np.argmin(times))
        label = f"{seq[0].title()} → {seq[1].title()}: best stop lap {laps[i]} (+{times[i]:.1f}s)"
        ax.plot(laps, times, color=color, label=label)
        ax.plot([laps[i]], [times[i]], "o", color=color, markersize=6)
    ax.legend(loc="upper center")
    ax.set_ylim(-1, 30)
    ax.set_xlabel("Pit stop lap")
    ax.set_ylabel("Race time vs best one-stop (s)")
    ax.set_title(f"One-stop pit window, {track.name}")
    save(fig, "pit_window.png")


def fig_lap_trace(track):
    fig, ax = plt.subplots(figsize=(7, 4))
    one = best_strategy(track, 1).strategy
    two = best_strategy(track, 2).strategy
    for strat, color in ((one, BLUE), (two, ORANGE)):
        r = simulate_race(track, strat)
        times = np.array(r.lap_times)
        laps = np.arange(1, track.laps + 1)
        green = np.array([lap not in r.pit_laps for lap in laps])
        ax.plot(laps[green], times[green], color=color, marker="o", markersize=2.5, linestyle="none")
        ax.plot(laps, np.where(green, times, np.nan), color=color, linewidth=1.2)
        label_end(ax, laps[-1], times[-1], f"{strat.label}\n{r.total_time:.1f}s", color)
    ax.set_xlim(0, track.laps + 12)
    ax.set_xlabel("Lap")
    ax.set_ylabel("Lap time (s, in-laps hidden)")
    ax.set_title(f"Best one-stop vs best two-stop, clean race, {track.name}")
    save(fig, "lap_trace.png")


def fig_monte_carlo(track, n_sims):
    one = best_per_compound_sequence(track, 1)[0].strategy
    two = best_per_compound_sequence(track, 2)[0].strategy
    mc = run_monte_carlo(track, [one, two], n_sims, seed=0)
    delta = mc.times[:, 0] - mc.times[:, 1]  # >0: two-stop faster
    has_sc = mc.sc_counts > 0
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.arange(np.floor(delta.min()), np.ceil(delta.max()) + 1, 1.0)
    ax.hist(
        [delta[~has_sc], delta[has_sc]],
        bins=bins,
        stacked=True,
        color=[BLUE, ORANGE],
        edgecolor="white",
        linewidth=1,
        label=[f"No Safety Car ({(~has_sc).mean():.0%})", f"At least one Safety Car ({has_sc.mean():.0%})"],
    )
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_xlim(-18, 18)
    ax.text(1.0, ax.get_ylim()[1] * 0.95, f"{two.label} faster →", color=INK, fontsize=9, va="top")
    ax.text(
        -0.5, ax.get_ylim()[1] * 0.95, f"← {one.label} faster", color=INK, fontsize=9, va="top", ha="right"
    )
    ax.set_xlabel(f"Race time of {one.label} minus {two.label} (s)")
    ax.set_ylabel("Simulated races")
    ax.set_title(f"One-stop vs two-stop over {n_sims:,} races, {track.name}")
    ax.legend(loc="center left")
    save(fig, "monte_carlo.png")
    return mc


def fig_rl(track, episodes, eval_races):
    env = PitStopEnv(track, "MEDIUM", seed=1)
    agent = QLearningAgent(env, seed=1)
    log = agent.train(episodes)
    one = best_strategy(track, 1).strategy
    two = best_strategy(track, 2).strategy
    rng = np.random.default_rng(2)
    times = np.empty((eval_races, 3))
    for i in range(eval_races):
        sc = Scenario.sample(track, rng)
        times[i, 0] = agent.run_race(sc)["total_time"]
        times[i, 1] = simulate_race(track, one, sc, react_to_sc=True).total_time
        times[i, 2] = simulate_race(track, two, sc, react_to_sc=True).total_time

    window = 5000
    rt = np.array(log.race_times)
    rolling = np.convolve(rt, np.ones(window) / window, mode="valid")
    x = np.arange(window, len(rt) + 1) * (episodes / len(rt))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, rolling, color=BLUE, linewidth=1.5)
    refs = sorted(
        ((times[:, 1].mean(), one.label, AQUA), (times[:, 2].mean(), two.label, ORANGE)), reverse=True
    )
    for (value, text, color), va in zip(refs, ("bottom", "top")):
        ax.axhline(value, color=color, linewidth=1.5, linestyle="--")
        offset = 1.0 if va == "bottom" else -1.0
        ax.text(episodes * 0.02, value + offset, f"fixed {text}", color=INK, fontsize=9, va=va)
    label_end(ax, x[-1], rolling[-1], "Q-learning\n(with exploration)", BLUE)
    ax.set_xlim(0, episodes * 1.22)
    ax.set_ylim(min(r[0] for r in refs) - 6, None)
    ax.set_xlabel("Training episode")
    ax.set_ylabel(f"Mean race time, rolling {window:,} races (s)")
    ax.set_title(f"Pit-stop agent learning curve, {track.name}")
    save(fig, "rl_learning_curve.png")

    clean = agent.run_race(Scenario())
    return {
        "agent_mean": float(times[:, 0].mean()),
        "one_stop": [one.label, float(times[:, 1].mean())],
        "two_stop": [two.label, float(times[:, 2].mean())],
        "agent_clean_pit_laps": clean["pit_laps"],
        "agent_clean_time": clean["total_time"],
        "agent_beats_both": float(np.mean(times[:, 0] < times[:, 1:].min(axis=1))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=250_000)
    parser.add_argument("--sims", type=int, default=5000)
    parser.add_argument("--eval", type=int, default=2000)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    track = get_track("bahrain")
    fig_degradation(track)
    fig_pit_window(track)
    fig_lap_trace(track)
    mc = fig_monte_carlo(track, args.sims)
    print(mc.format_table())
    print(json.dumps(fig_rl(track, args.episodes, args.eval), indent=2))


if __name__ == "__main__":
    main()
