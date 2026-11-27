import gzip
import json

import pytest

pytest.importorskip("numpy")
from task2drone.evidence import archive_sweep, verify_archive
from task2drone.payload_gap import run_sweep
from task2drone.adapters.mujoco import RaceSettings


def test_archive_is_portable_audited_and_detects_corruption(tmp_path):
    source = tmp_path / "source"
    run_sweep(source,payloads_kg=(1.,),gaps_m=(.3,.7),settings=RaceSettings(12,12))
    output = tmp_path / "evidence"
    manifest = archive_sweep(source,output,make_plots=False)
    assert manifest["candidate_trials"] == 54
    assert manifest["backend_evaluations"] == 0
    assert verify_archive(output)["candidate_trials"] == 54
    report = json.loads((output/"sweep.json").read_text())
    assert all("run_path" not in c for c in report["cells"])
    with gzip.open(output/"trials.jsonl.gz","rt") as handle:
        rows=[json.loads(line) for line in handle]
    assert len(rows)==54
    (output/"sweep.json").write_text("{}")
    with pytest.raises(ValueError,match="hash|integrity"):
        verify_archive(output)


def test_incomplete_evidence_is_rejected_before_output_mutation(tmp_path):
    source=tmp_path/"incomplete"
    source.mkdir()
    (source/"sweep.json").write_text(json.dumps({"execution_state":"running"}))
    output=tmp_path/"bad_archive"
    with pytest.raises(ValueError,match="complete"):
        archive_sweep(source,output,make_plots=False)
    assert not output.exists()


def test_summary_disagreement_with_raw_trials_is_rejected(tmp_path):
    source=tmp_path/"source"
    run_sweep(source,payloads_kg=(1.,),gaps_m=(.7,),settings=RaceSettings(12,12))
    data=json.loads((source/"sweep.json").read_text())
    data["cells"][0]["feasible_count"]=1
    (source/"sweep.json").write_text(json.dumps(data))
    output=tmp_path/"bad"
    with pytest.raises(ValueError,match="summary|feasible"):
        archive_sweep(source,output,make_plots=False)
    assert not output.exists()


@pytest.mark.parametrize("mutation",["duplicate_cell","swapped_paths","duplicate_design","rollouts","baseline"])
def test_raw_identity_and_measurements_are_audited(tmp_path,mutation):
    source=tmp_path/"source"
    run_sweep(source,payloads_kg=(1.,),gaps_m=(.3,.7),settings=RaceSettings(12,12))
    data=json.loads((source/"sweep.json").read_text())
    if mutation=="duplicate_cell":
        data["cells"][1]=data["cells"][0]
    elif mutation=="swapped_paths":
        a,b=data["cells"]
        a["run_path"],b["run_path"]=b["run_path"],a["run_path"]
    elif mutation=="duplicate_design":
        from pathlib import Path
        path=Path(data["cells"][0]["run_path"])
        raw=json.loads(path.read_text())
        raw["trials"][1]=raw["trials"][0]
        path.write_text(json.dumps(raw))
    elif mutation=="rollouts":
        data["physics_rollouts"]=100
    else:
        data["cells"][0]["fixed_hardware"]["time_s"]=1.
    (source/"sweep.json").write_text(json.dumps(data))
    output=tmp_path/"bad"
    with pytest.raises(ValueError):
        archive_sweep(source,output,make_plots=False)
    assert not output.exists()


@pytest.mark.parametrize("mutation",["empty_inventory","missing_raw","size","format"])
def test_manifest_requires_payload_inventory_and_sizes(tmp_path,mutation):
    source=tmp_path/"source"
    run_sweep(source,payloads_kg=(1.,),gaps_m=(.7,),settings=RaceSettings(12,12))
    output=tmp_path/"evidence"
    archive_sweep(source,output,make_plots=False)
    data=json.loads((output/"manifest.json").read_text())
    if mutation=="empty_inventory":
        data["files"]={}
    elif mutation=="missing_raw":
        del data["files"]["trials.jsonl.gz"]
        (output/"trials.jsonl.gz").unlink()
    elif mutation=="size":
        data["files"]["sweep.json"]["bytes"]+=1
    else:
        data["format"]="unknown"
    (output/"manifest.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        verify_archive(output)


def test_failed_export_does_not_leave_a_partial_destination(tmp_path,monkeypatch):
    import task2drone.payload_gap as module
    source=tmp_path/"source"
    run_sweep(source,payloads_kg=(1.,),gaps_m=(.7,),settings=RaceSettings(12,12))
    def fail(*args,**kwargs):
        raise RuntimeError("Test plotting failure")
    monkeypatch.setattr(module,"plot_sweep",fail)
    output=tmp_path/"evidence"
    with pytest.raises(RuntimeError):
        archive_sweep(source,output)
    assert not output.exists()


def test_comparison_rejects_different_mission_budgets(tmp_path):
    source,old=tmp_path/"source",tmp_path/"old"
    run_sweep(source,payloads_kg=(1.,),gaps_m=(.7,),settings=RaceSettings(12,12))
    run_sweep(old,payloads_kg=(1.,),gaps_m=(.7,),cost_budget_usd=301,settings=RaceSettings(12,12))
    with pytest.raises(ValueError,match="comparison|budget"):
        archive_sweep(source,tmp_path/"bad",previous=old,make_plots=False)


def test_generating_and_archive_fingerprints_are_distinct_and_honest(tmp_path,monkeypatch):
    import task2drone.evidence as module
    source=tmp_path/"source"
    report=run_sweep(source,payloads_kg=(1.,),gaps_m=(.7,),settings=RaceSettings(12,12))
    generated=report["execution_provenance"]
    monkeypatch.setattr(module,"runtime_provenance",lambda:{"code_sha256":"export-time-only"})
    manifest=archive_sweep(source,tmp_path/"recorded",make_plots=False)
    assert manifest["execution_provenance"]==generated
    assert manifest["archive_provenance"]["code_sha256"]=="export-time-only"
    data=json.loads((source/"sweep.json").read_text())
    data.pop("execution_provenance")
    (source/"sweep.json").write_text(json.dumps(data))
    historical=archive_sweep(source,tmp_path/"historical",make_plots=False)
    assert historical["execution_provenance"] is None
    assert "Historical" in historical["execution_provenance_note"]
