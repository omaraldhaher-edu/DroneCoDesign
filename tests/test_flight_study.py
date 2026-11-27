import json

import pytest

pytest.importorskip("numpy")
from task2drone.flight_study import run_study
from task2drone.adapters.mujoco import RaceSettings
from task2drone.models import EvaluationResult, Metrics
from task2drone.provenance import provenance


class FastEvaluator:
    def evaluate(self, request):
        v = request.vehicle
        return EvaluationResult(status="ok", metrics=Metrics(v.cost_usd, v.total_mass_kg, True, 1., .01),
                                constraint_violations={}, provenance=provenance(request))


class PartiallyUnknown(FastEvaluator):
    def evaluate(self, request):
        if "1700" in request.vehicle.components.propulsion_pair_id:
            v = request.vehicle
            return EvaluationResult(status="timeout", metrics=Metrics(v.cost_usd, v.total_mass_kg, False),
                                    constraint_violations={}, provenance=provenance(request),
                                    failure_code="TEST_TIMEOUT", failure_message="Unknown outcome")
        return super().evaluate(request)


def test_matrix_keeps_searches_independent_and_handles_no_affordable_winner(tmp_path):
    output = tmp_path / "study"
    report = run_study(output, environments=("open_figure8_v1", "technical_figure8_v1"),
                       budgets_usd=(1., 210.), optimizer_seeds=(0, 7), max_evaluations=2,
                       settings=RaceSettings(8, 8), evaluator_factory=FastEvaluator,
                       save_replays=False)
    # Once per exhaustive order, twice per evolutionary random seed.
    assert len(report["runs"]) == 2 * 2 * 3
    assert all(row["backend_evaluations"] <= 2 and row["cache_hits"] == 0 for row in report["runs"])
    empty = [row for row in report["runs"] if row["budget_usd"] == 1]
    assert all(row["best_objective"] is None for row in empty)
    assert all(row["oracle_infeasibility_proven"] for row in empty)
    assert all(row["oracle_objective"] is not None for row in report["runs"] if row["budget_usd"] == 210)
    assert report["physics_rollouts"] == 0  # injected mock, never call these real flights
    assert (output / "comparison.csv").exists()
    assert (output / "catalog_sources.json").exists()
    data = json.loads((output / "study.json").read_text())
    assert data["catalog"]["vehicle_model_version"].startswith("manufacturer-static-v1:")
    assert all("max_twr_baseline" in item for item in data["conditions"])


def test_matrix_validates_whole_request_before_creating_files(tmp_path):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="environment"):
        run_study(output, environments=("open_figure8_v1", "unknown"), save_replays=False)
    assert not output.exists()
    with pytest.raises(ValueError, match="unique|nonempty"):
        run_study(output, environments=("open_figure8_v1", "open_figure8_v1"), save_replays=False)
    assert not output.exists()


def test_unknown_oracle_never_claims_an_optimality_gap(tmp_path):
    report = run_study(tmp_path / "unknown", environments=("open_figure8_v1",), budgets_usd=(300.,),
                       optimizer_seeds=(0,), max_evaluations=2, settings=RaceSettings(8, 8),
                       evaluator_factory=PartiallyUnknown, save_replays=False)
    for row in report["runs"]:
        assert row["oracle_incumbent_objective"] is not None
        assert row["oracle_optimality_proven"] is False
        assert row["oracle_objective"] is None
        assert row["absolute_gap_to_oracle"] is None


def test_close_budgets_and_payloads_keep_distinct_artifacts(tmp_path):
    output = tmp_path / "close"
    report = run_study(output, environments=("open_figure8_v1",),
                       budgets_usd=(210., 210.00001), payloads_kg=(.3, .3000001),
                       optimizer_seeds=(0,), max_evaluations=1, settings=RaceSettings(8, 8),
                       evaluator_factory=FastEvaluator, save_replays=False)
    oracles = list(output.glob("*/budget_*/oracle.json"))
    assert len(oracles) == 4
    assert len({json.loads(path.read_text())["trials"][0]["requests"][0]["mission"]["max_cost_usd"]
                for path in oracles}) == 2
    assert len(report["conditions"]) == 4
