# Race Strategy Simulator

[![CI](https://github.com/NoT-Guerra/race-strategy-simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/NoT-Guerra/race-strategy-simulator/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A Formula 1 race strategy simulator written in Python. It answers the question a
strategy engineer asks before every race: **one stop or two, and when?**

- **Lap-time model**: fuel load, tyre degradation with a performance cliff, compound
  offsets, pit-lane loss, and a heavier car wearing its tyres faster.
- **Strategy optimiser**: exhaustive search over every legal one-stop and two-stop
  strategy (two compounds required, minimum stint length), in milliseconds thanks to
  precomputed stint costs.
- **Monte Carlo engine**: thousands of races with random Safety Cars and lap-time
  noise. Every strategy runs on the same random scenarios, so differences come from
  the strategy and not from luck. Strategies can react to a Safety Car by bringing
  their stop forward (the "cheap stop").
- **Reinforcement learning agent**: a tabular Q-learning agent that decides lap by
  lap whether to pit and which compound to fit, learning purely from simulated races.
- **FastF1 calibration**: fit base pace and degradation per compound from real race
  laps.

The `bahrain`, `monza` and `silverstone` presets use plausible, illustrative numbers
in the range of recent F1 seasons. The `bahrain2022` and `belgium2026` presets are
**measured from real races** (see [Real data](#real-data-2022-vs-2026)).

## Results (Bahrain preset)

### Tyre model and pit window

| Tyre degradation | One-stop pit window |
|---|---|
| ![Tyre model](docs/figures/tyre_model.png) | ![Pit window](docs/figures/pit_window.png) |

Softs are fastest for about ten laps, then fall off a cliff around lap 18. Starting
on the hard tyre and stopping on lap 31 is the best one-stop; medium-hard on lap 24
is only 0.7 s slower. A stop five laps away from the optimum costs 2 to 3.5 s.

### One stop or two?

![Lap trace](docs/figures/lap_trace.png)

In a clean race the best two-stop, **M-M-S stopping on laps 20 and 40**, beats the
best one-stop by **3.5 s**: the extra 23 s in the pit lane is paid back by running
fresher tyres on a lighter car.

![Monte Carlo](docs/figures/monte_carlo.png)

Over 5,000 simulated races, a Safety Car appears in 43% of them. Without one, the
two-stop always wins by about 3.5 s. With one, the gap spreads from about -20 s to +20 s,
depending on when the Safety Car comes out and which strategy can use it for a cheap
stop.

| Strategy | Mean race time | Gap | Std | Wins |
|---|---|---|---|---|
| M-M-S (20, 40) | 1:33:10.1 | +0.00 s | 104.7 s | 85.0% |
| H-M (31) | 1:33:12.9 | +2.79 s | 103.7 s | 15.0% |

### Reinforcement learning agent

![RL learning curve](docs/figures/rl_learning_curve.png)

The agent starts on mediums and knows nothing about the lap-time model: it only sees
the lap, tyre age, compound, Safety Car status and number of stops, and receives the
time lost on each lap as a (negative) reward. After 250,000 training races (about
two minutes on a laptop):

- in a clean race it **lands next to the optimiser's answer**: it stops on laps 20 and
  42 instead of 20 and 40, and finishes in 5514.0 s vs the 5512.7 s optimum;
- over 2,000 random races its mean time (5590.8 s) beats the best fixed one-stop
  (5591.5 s) and is within 2.1 s of the best fixed two-stop (5588.7 s), both of which
  already react to Safety Cars.

The environment uses a few standard tricks to make tabular Q-learning work on a
57-lap horizon: backward updates over each episode, exploring starts (half of the
episodes start mid-race, some under Safety Car), pessimistic initialisation, a
minimum visit count before an action is trusted, and a reward that removes what the
agent cannot influence (lap noise, the slow Safety Car laps themselves) so the
optimal policy is unchanged but the variance drops. It is a small-scale cousin of
the multi-agent PPO used in my thesis on
[cooperative UAV navigation](https://github.com/NoT-Guerra/Tesi_Implementazione_MAPPO_UAV).

## Real data: 2022 vs 2026

The companion project [f1-telemetry-analysis](https://github.com/NoT-Guerra/f1-telemetry-analysis)
measures, from the FastF1 timing of the 2022 Bahrain Grand Prix, the fuel-corrected
pace and degradation of each compound and the green-flag pit loss. Its output,
[`data/bahrain2022_race_params.json`](data/bahrain2022_race_params.json), feeds the
`bahrain2022` preset:

| Compound | Pace on new tyre (empty tank) | Degradation | Stints measured |
|---|---|---|---|
| Soft | 95.59 s | 0.179 s/lap | 47 |
| Medium | 96.51 s (+0.92) | 0.129 s/lap | 23 |
| Hard | 96.47 s (+0.88) | 0.142 s/lap | 7 |

Pit loss: 23.1 s (median of 31 green-flag stops). With these numbers the simulator strongly prefers two stops:

```
$ racesim --track bahrain2022 compare --sims 2000
strategy                    mean   Δ best    std       p10       p90    wins
S-S-M (19, 38)         1:36:01.8    +0.00 106.72 1:34:40.7 1:38:12.2   99.8%
S-M (24)               1:36:26.9   +25.09 104.17 1:35:07.6 1:38:31.2    0.2%
```

This is consistent with the race itself: the 77 measured stints across about 20
cars mean that most drivers stopped two or three times. One race only
gives linear degradation; the tyre cliffs and Safety Car rate keep the preset
defaults.

### 2026: Belgian Grand Prix

The 2026 cars start with about 70 kg of fuel instead of 100 kg. The `belgium2026`
preset comes from the 2026 Belgian Grand Prix
([`data/belgium2026_race_params.json`](data/belgium2026_race_params.json)), chosen
because all three compounds have a usable fit with the expected ordering of
degradation and the pit loss is a clean green-flag value:

| Compound | Pace on new tyre (empty tank) | Degradation | Stints measured |
|---|---|---|---|
| Soft | 112.28 s (+2.18) | 0.078 s/lap | 6 |
| Medium | 110.10 s | 0.050 s/lap | 13 |
| Hard | 110.72 s (+0.62) | 0.034 s/lap | 23 |

Pit loss: 21.8 s (median of 7 green-flag stops). Here the answer flips to **one stop**:

```
$ racesim --track belgium2026 compare --sims 2000
strategy                    mean   Δ best    std       p10       p90    wins
M-H (25)               1:24:04.4    +0.00 128.96 1:22:24.7 1:26:41.1   99.7%
M-H-M (18, 26)         1:24:14.8   +10.46 128.80 1:22:35.2 1:26:54.1    0.3%
```

Again consistent with the race: 42 stints for about 20 cars means most drivers
stopped once. Caveat: the soft's pace comes from only 6 stints, and across the 2026
season the harder compounds tend to look faster than expected after fuel correction,
which suggests the simple fuel model does not capture everything (track evolution,
for example).

Any other `race_params.json` can be loaded the same way (compounds without a valid
fit are skipped):

```python
from racesim.calibration import track_from_race_params

track = track_from_race_params("race_params.json")
```

## Installation

```bash
git clone https://github.com/NoT-Guerra/race-strategy-simulator.git
cd race-strategy-simulator
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core + tests + plots
pip install -e ".[fastf1]"       # optional: real data calibration
```

The core library only depends on NumPy.

## Usage

### Command line

```bash
# Rank strategies in a clean race
racesim --track bahrain optimise

# Monte Carlo: best one-stop vs best two-stop, 5,000 races
racesim --track bahrain compare --sims 5000

# Compare your own strategies (S/M/H, pit laps after the colon)
racesim --track silverstone compare "M-H:23" "S-M-S:15,35" "H-S:32"

# Lap-by-lap trace of one race with a random scenario
racesim --track monza race "M-S:31" --seed 7

# Train and evaluate the RL agent
racesim --track bahrain train --episodes 250000
```

Example output of `racesim --track bahrain optimise --top 3`:

```
Best 1-stop strategies (clean race):
  H-M (31)                5532.2s  (+0.0)
  M-H (24)                5532.9s  (+0.7)
  H-S (36)                5536.3s  (+4.2)

Best 2-stop strategies (clean race):
  M-M-S (20, 40)          5528.6s  (+0.0)
  H-S-S (24, 40)          5528.8s  (+0.3)
  M-S-M (20, 36)          5529.0s  (+0.4)
```

### Python API

```python
from racesim import Strategy, get_track, run_monte_carlo, simulate_race

track = get_track("bahrain").with_overrides(sc_probability=0.02)  # a busier race
one_stop = Strategy(("HARD", "MEDIUM"), (31,))
two_stop = Strategy(("MEDIUM", "MEDIUM", "SOFT"), (20, 40))

print(simulate_race(track, one_stop).total_time)
print(run_monte_carlo(track, [one_stop, two_stop], n_sims=2000).format_table())
```

### Calibrating from real data (FastF1)

```python
from racesim import get_track
from racesim.calibration import calibrate, load_race_laps

laps = load_race_laps(2022, "Bahrain", cache_dir="fastf1_cache")
track = calibrate(get_track("bahrain"), laps)  # base pace + per-compound degradation
print(track.compounds)
```

`calibrate` drops in/out laps, Safety Car and VSC laps, wet tyres and outliers,
corrects lap times for fuel burn, then estimates the degradation of each compound
with **stint fixed effects**: every driver stint gets its own intercept (car and
driver pace) and the slope `b` in `a_stint + b * tyre_age` is shared by all stints of
that compound. The compound's pace on a new tyre is the median stint intercept. This
is the same estimator that f1-telemetry-analysis uses to write `race_params.json`, so
`calibrate` and the measured presets agree.

Why not a single regression over all laps? Because tyre age and car pace are
correlated: fast cars, slow cars and different strategies run different stint
lengths, so a pooled fit mixes car pace into the tyre slope. On the 2022 Bahrain
Grand Prix (FastF1 data, same clean-lap filter and fuel model):

| Compound | Within-stint slope (used) | Pooled slope (previous version) |
|---|---|---|
| Soft | 0.174 s/lap | 0.097 s/lap |
| Medium | 0.126 s/lap | 0.158 s/lap |
| Hard | 0.146 s/lap | 0.106 s/lap |

The within-stint values match the ones measured independently by f1-telemetry-analysis
(0.179 / 0.129 / 0.142 s/lap; the small gap comes from its slightly different lap
filter), while the pooled fit even gets the order of the compounds wrong. A test on
synthetic data reproduces the effect: with fast cars stopping early and cars 1.5 s
slower running long stints, the pooled slope is 0.102 s/lap against a true 0.070,
and the within-stint fit recovers 0.070.

The companion project [f1-telemetry-analysis](https://github.com/NoT-Guerra/f1-telemetry-analysis)
explores the same FastF1 data in more depth. Note: since October 2026 the official F1
timing archive needs an F1 TV login; the 2021 and 2022 seasons can still be
downloaded without one through the FastF1 mirror.

### Regenerating the figures

```bash
python scripts/make_figures.py   # about 2 minutes, writes docs/figures/*.png
```

## The model

Lap time on a green-flag lap:

```
t = base_lap_time
  + compound.offset
  + degradation(tyre_age) * (1 + fuel_wear * fuel / start_fuel)
  + fuel_effect * fuel(lap)
  + noise

degradation(age) = a * age + b * age² + c * max(0, age - cliff_age)²
```

- A pit stop adds `pit_loss` to the in-lap (`sc_pit_loss` under Safety Car).
- Under Safety Car every lap takes `sc_lap_factor * base_lap_time` and tyres age at
  `sc_tyre_wear` laps per lap.
- Safety Cars are deployed with a fixed probability per lap and last 3 to 6 laps.
- **Fuel**: by default the car starts with 100 kg, burns it evenly over the race and
  each kg costs 0.03 s per lap, the same model used by
  [f1-telemetry-analysis](https://github.com/NoT-Guerra/f1-telemetry-analysis) to
  fuel-correct real lap times (70 kg from 2026). Using the same numbers on both sides
  matters: the measured presets are *empty-tank* paces, and adding fuel back with a
  different model would bias the base pace and the degradation.

All parameters live in [`TrackConfig`](src/racesim/config.py) and can be overridden.

## Project structure

```
src/racesim/
├── config.py        # Compound and TrackConfig dataclasses, track presets
├── laptime.py       # deterministic lap-time model
├── strategy.py      # Strategy definition and regulation checks
├── race.py          # lap-by-lap simulator, Safety Car sampling, scenarios
├── optimizer.py     # exhaustive one-stop / two-stop search
├── montecarlo.py    # Monte Carlo comparison and statistics
├── calibration.py   # FastF1 data cleaning, stint fixed-effects fit
├── cli.py           # `racesim` command
└── rl/
    ├── env.py       # Gymnasium-style pit-stop environment
    └── q_learning.py# tabular Q-learning agent
data/                # measured race parameters (Bahrain 2022, Belgium 2026)
tests/               # pytest suite (42 tests, runs in ~2 s)
scripts/             # figure generation
```

## Limitations

- Single car, no traffic, overtaking or undercut/overcut against rivals: the
  simulator minimises race time, not finishing position.
- Safety Car deployment is uniform over the race; real Safety Cars cluster on the
  opening laps and at specific corners.
- No weather, red flags or Virtual Safety Car.
- The RL agent is tabular, so it must be retrained for each track and starting
  compound.

Natural next steps: a multi-car model with position-based rewards (where the
multi-agent ideas from the thesis would apply directly), VSC periods, and a deep RL
agent that generalises across tracks.

## License

[MIT](LICENSE) © 2026 Nicholas Guerra
