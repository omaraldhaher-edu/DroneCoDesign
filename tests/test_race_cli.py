import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")

def test_no_feasible_design_has_no_winner_artifact(tmp_path):
    race = importlib.import_module("task2drone.race")
    from task2drone.search import SearchConfig
    output = tmp_path / "none"
    run = race.run_race(output, SearchConfig(method="exhaustive"), max_evaluations=0, cost_budget_usd=1)
    assert run.best is None
    assert not (output / "best_flight.json").exists()
    assert json.loads((output / "summary.json").read_text())["best_candidate"] is None


def test_real_search_saves_a_reproducible_winner_and_replay_checks_it(tmp_path):
    pytest.importorskip("mujoco")
    race = importlib.import_module("task2drone.race")
    replay = importlib.import_module("task2drone.replay")
    from task2drone.adapters.mujoco import RaceSettings
    from task2drone.search import SearchConfig
    output = tmp_path / "real"
    run = race.run_race(output, SearchConfig(method="evolutionary", population_size=2),
                        max_evaluations=2, settings=RaceSettings(min_lap_time_s=13, max_lap_time_s=13))
    assert run.best is not None
    artifact = replay.load_flight(output / "best_flight.json")
    sim = replay.create_replay_sim(artifact)
    assert sim.design.total_mass == pytest.approx(run.best.vehicle.total_mass_kg)
    assert sim.ref.w == pytest.approx(2 * 3.141592653589793 / 13)
    assert artifact.outcome.success and len(artifact.outcome.trajectory) > 10
    summary = json.loads((output / "summary.json").read_text())
    assert summary["fixed_reference_baseline_time_s"] is not None
    assert (output / "fixed_reference_baseline.json").exists()
    completed = subprocess.run([sys.executable, "-m", "task2drone.replay", str(output / "best_flight.json"), "--check"],
                               text=True, capture_output=True)
    assert completed.returncode == 0, completed.stderr
    assert "lap_time_s" in completed.stdout
    data = json.loads((output / "best_flight.json").read_text())
    data["outcome"]["reference_lap_time_s"] = 100
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="pace"):
        replay.load_flight(invalid)


def test_joint_search_and_fixed_hardware_receive_same_tuning_protocol(tmp_path):
    pytest.importorskip("mujoco")
    from task2drone.race import run_race
    from task2drone.inner import InnerSettings
    from task2drone.search import SearchConfig
    from task2drone.adapters.tuned import BACKEND
    from task2drone.replay import load_flight
    output=tmp_path/"joint"
    run=run_race(output,SearchConfig(method="evolutionary",population_size=2),max_evaluations=1,
                 settings=InnerSettings(rollout_budget=12,min_lap_time_s=12,max_lap_time_s=13))
    assert run.best is not None
    problem=json.loads((output/"problem.json").read_text())
    baseline=json.loads((output/"baseline.json").read_text())
    assert problem["backend"]==baseline["requests"][0]["backend"]==BACKEND
    assert problem["inner_loop_settings"]==baseline["requests"][0]["inner_loop_settings"]
    assert load_flight(output/"best_flight.json").outcome.success
    summary=json.loads((output/"summary.json").read_text())
    assert summary["physics_rollouts"]==12 and summary["baseline_physics_rollouts"]==12
