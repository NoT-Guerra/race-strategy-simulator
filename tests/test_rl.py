import pytest

from racesim.optimizer import best_strategy
from racesim.race import Scenario
from racesim.rl import PitStopEnv, QLearningAgent
from racesim.rl.env import STAY_OUT


def test_env_episode_matches_simulator_time(track):
    env = PitStopEnv(track, "SOFT", seed=0)
    obs = env.reset(Scenario())
    assert obs.lap == 1 and obs.stops == 0 and not obs.two_compounds_used
    total_reward, done = 0.0, False
    while not done:
        action = 3 if obs.lap == 8 else STAY_OUT  # pit for HARD at the end of lap 8
        obs, reward, done, info = env.step(action)
        total_reward += reward
    assert info["pit_laps"] == [8]
    assert total_reward == pytest.approx(-(info["total_time"] - track.laps * track.base_lap_time))


def test_rule_penalty_when_one_compound(track):
    env = PitStopEnv(track, "SOFT", rule_penalty=1000.0)
    env.reset(Scenario())
    done = False
    while not done:
        _, reward, done, _ = env.step(STAY_OUT)
    assert reward < -1000.0


def test_max_stops_is_enforced(track):
    env = PitStopEnv(track, "SOFT", max_stops=1)
    env.reset(Scenario())
    env.step(2)
    obs, _, _, _ = env.step(3)
    assert obs.stops == 1


def test_random_start_is_consistent(track):
    env = PitStopEnv(track, "SOFT", seed=4)
    for _ in range(50):
        obs = env.reset(random_start=True)
        assert 1 <= obs.lap < track.laps
        assert obs.tyre_age < max(obs.lap, 1) or obs.tyre_age == 0
        assert obs.stops > 0 or not obs.two_compounds_used


def test_agent_learns_a_good_clean_race(track):
    calm = track.with_overrides(sc_probability=0.0, lap_noise=0.0)
    env = PitStopEnv(calm, "SOFT", seed=0)
    agent = QLearningAgent(env, seed=0, min_visits=3)
    agent.train(6000)
    result = agent.run_race(Scenario())
    optimum = min(best_strategy(calm, s).total_time for s in (1, 2))
    assert result["pit_laps"], "the agent must stop to use a second compound"
    assert result["total_time"] < optimum + 3.0
