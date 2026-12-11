"""Command line interface: ``racesim <command> --help``."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .config import PRESETS, get_track
from .montecarlo import run_monte_carlo
from .optimizer import best_per_compound_sequence
from .race import Scenario, simulate_race
from .strategy import Strategy


def _parse_strategy(text: str) -> Strategy:
    """Parse ``"M-H:22"`` or ``"S-M-H:14,35"``."""
    letters = {"S": "SOFT", "M": "MEDIUM", "H": "HARD"}
    seq, _, laps = text.partition(":")
    compounds = tuple(letters.get(c.strip().upper(), c.strip()) for c in seq.split("-"))
    pit_laps = tuple(int(p) for p in laps.split(",") if p.strip())
    return Strategy(compounds, pit_laps)


def cmd_optimise(args: argparse.Namespace) -> None:
    track = get_track(args.track)
    print(f"{track.name}: {track.laps} laps, pit loss {track.pit_loss:.1f}s\n")
    for stops in (1, 2):
        print(f"Best {stops}-stop strategies (clean race):")
        ranked = best_per_compound_sequence(track, stops)
        best = ranked[0].total_time
        for r in ranked[: args.top]:
            print(f"  {r.strategy.label:<20} {r.total_time:9.1f}s  (+{r.total_time - best:.1f})")
        print()


def cmd_compare(args: argparse.Namespace) -> None:
    track = get_track(args.track)
    if args.strategy:
        strategies = [_parse_strategy(s) for s in args.strategy]
    else:
        strategies = [best_per_compound_sequence(track, s)[0].strategy for s in (1, 2)]
    result = run_monte_carlo(track, strategies, args.sims, seed=args.seed, react_to_sc=not args.no_react)
    share = np.mean(result.sc_counts > 0)
    print(f"{track.name}: {args.sims} simulated races, Safety Car in {share:.0%} of them\n")
    print(result.format_table())


def cmd_race(args: argparse.Namespace) -> None:
    track = get_track(args.track)
    strategy = _parse_strategy(args.strategy)
    scenario = Scenario.sample(track, np.random.default_rng(args.seed)) if args.seed is not None else None
    result = simulate_race(track, strategy, scenario, react_to_sc=True)
    sc = scenario.sc_laps if scenario else frozenset()
    for lap, (t, c, a) in enumerate(zip(result.lap_times, result.compounds, result.tyre_ages), 1):
        flags = (" SC" if lap in sc else "") + (" PIT" if lap in result.pit_laps else "")
        print(f"lap {lap:2d}  {c:<6} age {a:4.1f}  {t:7.2f}s{flags}")
    print(f"\nTotal: {result.total_time:.1f}s, stops on laps {result.pit_laps}")


def cmd_train(args: argparse.Namespace) -> None:
    from .optimizer import best_strategy
    from .rl import PitStopEnv, QLearningAgent

    track = get_track(args.track)
    env = PitStopEnv(track, args.start, seed=args.seed)
    agent = QLearningAgent(env, seed=args.seed)
    print(f"Training for {args.episodes} episodes...")
    agent.train(args.episodes)
    fixed = [best_strategy(track, s).strategy for s in (1, 2)]
    rng = np.random.default_rng(args.seed + 1)
    times = np.empty((args.eval, 3))
    for i in range(args.eval):
        scenario = Scenario.sample(track, rng)
        times[i, 0] = agent.run_race(scenario)["total_time"]
        for j, s in enumerate(fixed, 1):
            times[i, j] = simulate_race(track, s, scenario, react_to_sc=True).total_time
    clean = agent.run_race(Scenario())
    print(f"Agent's clean-race stops: laps {clean['pit_laps']} ({clean['total_time']:.1f}s)")
    for name, col in zip(["RL agent", *(s.label for s in fixed)], times.T):
        print(f"  {name:<20} mean {col.mean():9.1f}s")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="racesim", description="F1 race strategy simulator")
    parser.add_argument("--track", default="bahrain", choices=sorted(PRESETS), help="track preset")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("optimise", help="rank 1-stop and 2-stop strategies in a clean race")
    p.add_argument("--top", type=int, default=5)
    p.set_defaults(func=cmd_optimise)

    p = sub.add_parser("compare", help="Monte Carlo comparison with random Safety Cars")
    p.add_argument("strategy", nargs="*", help='e.g. "M-H:24" "S-M-S:17,36" (default: best 1- and 2-stop)')
    p.add_argument("--sims", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-react", action="store_true", help="never bring a stop forward under SC")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("race", help="lap-by-lap trace of one strategy")
    p.add_argument("strategy", help='e.g. "M-H:24"')
    p.add_argument("--seed", type=int, default=None, help="random scenario seed (default: clean race)")
    p.set_defaults(func=cmd_race)

    p = sub.add_parser("train", help="train the Q-learning pit-stop agent")
    p.add_argument("--episodes", type=int, default=250_000)
    p.add_argument("--start", default="MEDIUM", help="starting compound")
    p.add_argument("--eval", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=cmd_train)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
