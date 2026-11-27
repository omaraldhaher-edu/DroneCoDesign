import json
import pytest
from task2drone.suite_audit import FORMAT,inventory,verify_inventory


def test_inventory_rejects_changed_missing_extra_and_empty_files(tmp_path):
    sample=tmp_path/"flight.json";sample.write_text('{"success":true}')
    manifest=tmp_path/"suite_manifest.json"
    def seal():manifest.write_text(json.dumps({"format":FORMAT,"files":inventory(tmp_path)}))
    seal();assert verify_inventory(tmp_path)["files"]==1
    cache=tmp_path/"__pycache__";cache.mkdir();(cache/"replay.pyc").write_bytes(b"generated runtime cache")
    assert verify_inventory(tmp_path)["files"]==1
    sample.write_text('{"success":false}')
    with pytest.raises(ValueError):verify_inventory(tmp_path)
    seal();sample.unlink()
    with pytest.raises(ValueError):verify_inventory(tmp_path)
    sample.write_text('restored');seal();(tmp_path/"extra").write_text('unlisted')
    with pytest.raises(ValueError):verify_inventory(tmp_path)
    manifest.write_text(json.dumps({"format":FORMAT,"files":{}}))
    with pytest.raises(ValueError):verify_inventory(tmp_path)
