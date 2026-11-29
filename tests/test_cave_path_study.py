"""Failed native flights must stay visible without becoming speedup claims."""
from dataclasses import fields,replace
import json
from pathlib import Path

import pytest

from task2drone.cave_path_study import motion_metrics,run
from task2drone.cave_replay import CaveNativeOutcome,SMOOTH_FIDELITY


def test_no_motion_duration_has_no_slow_fraction():
    assert motion_metrics({"trajectory":[]})["slow_fraction_below_0.1_m_s"] is None
    assert motion_metrics({"trajectory":[[0.]*11]})["slow_fraction_below_0.1_m_s"] is None


def test_study_preserves_native_errors_without_video_or_improvement(monkeypatch,tmp_path):
    source=Path(__file__).resolve().parents[1]/"results/cave_v3"
    manifest=json.loads((source/"native/run_manifest.json").read_text())
    baseline={}
    names={f.name for f in fields(CaveNativeOutcome)}
    for entry in manifest["runs"]:
        data=json.loads((source/entry["native_result"]).read_text())
        baseline[entry["winner_sha256"]]=CaveNativeOutcome(**{k:v for k,v in data.items() if k in names})
    def fail(artifact,**kwargs):
        old=baseline[artifact.source_sha256]
        if kwargs.get("trajectory_mode")=="legacy":return old
        return replace(old,success=False,failure_code="SIMULATOR_ERROR",failure_message="test error",
                       time_s=0.,energy_wh=0.,trajectory=[],fidelity=SMOOTH_FIDELITY)
    monkeypatch.setattr("task2drone.cave_path_study.verify_flight",fail)
    output=tmp_path/"failed_comparison"
    result=run(source,output,videos=True)
    assert result["complete"] and len(result["runs"])==9
    for row in result["runs"]:
        assert not row["smooth"]["success"]
        assert row["time_reduction_fraction"] is None and row["energy_reduction_fraction"] is None
        assert "video" not in row
    pytest.importorskip("matplotlib")
    from task2drone.cave_path_report import report
    report(output)
    svg=(output/"time_energy.svg").read_text()
    assert "SIMULATOR_ERROR" in svg
