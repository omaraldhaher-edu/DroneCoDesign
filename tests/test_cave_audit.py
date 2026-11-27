from copy import deepcopy
from dataclasses import asdict,replace
import pytest

from task2drone.cave_world import CaveSpec
from task2drone.cave_validation_audit import audit_training_groups,audit_plan_rows,native_status


def groups():
    output=[]
    for speed in (.8,1.3):
        for strategy in ("forward","panorama"):
            behavior={"cruise_m_s":speed,"scan_strategy":strategy,"clearance_m":.025}
            raw={"success":True,"time_s":10.,"energy_wh":1.,"behavior":behavior,"failure_code":None}
            output.append({"behavior":behavior,"success":True,"successes":3,"time_s":10.,"energy_wh":1.,
                "per_seed":[{"seed":s,"observation_seed":s,"outcome":deepcopy(raw)} for s in (0,17,29)]})
    return output


def test_exact_four_training_behaviors_and_raw_linkage():
    data=groups();assert audit_training_groups(data)==12
    wrong=deepcopy(data);wrong[1]=deepcopy(wrong[0])
    with pytest.raises(ValueError):audit_training_groups(wrong)
    wrong=deepcopy(data);wrong[0]["per_seed"][0]["outcome"]["behavior"]=wrong[1]["behavior"]
    with pytest.raises(ValueError):audit_training_groups(wrong)


def test_frozen_validation_needs_all_reserved_pairs_and_matched_controls():
    spec=CaveSpec();behavior=groups()[0]["behavior"]
    plan={"id":"sample","roles":["winner_budget_450"],"nominal_spec":asdict(spec),"behavior":behavior,
          "candidate":{"propulsion_pair_id":"emax_2207_1900_dal5046","battery_id":"tattu_1300_6s", "frame_id":"estimated_5in~lidar_2d~lightweight"}}
    rows=[]
    for i in range(101,109):
        rows.append({"frozen_id":"sample","split":"heldout_layout_noise","layout_seed":i,"noise_seed":900+i,
            "spec":asdict(replace(spec,seed=i,odometry_noise_m=.004)),"outcome":{"success":True,"failure_code":None,
                    "time_s":10.,"energy_wh":1.,"behavior":behavior}})
    for name,change in (("matched_noise_control",{}),("narrow",{"gap_width_m":.7}),
                        ("low_reflectance",{"reflectivity":.05}),("odometry_drift",{"odometry_noise_m":.01})):
        rows.append({"frozen_id":"sample","split":"stress","name":name,"noise_seed":501,"spec":asdict(replace(spec,**change)),
                     "outcome":{"success":False,"failure_code":"NO_OBSERVED_ROUTE","time_s":10.,"energy_wh":1.,"behavior":behavior}})
    assert audit_plan_rows(plan,rows)["successes"]==8
    with pytest.raises(ValueError):audit_plan_rows(plan,rows[1:])
    wrong=deepcopy(rows);wrong[1]=deepcopy(wrong[0])
    with pytest.raises(ValueError):audit_plan_rows(plan,wrong)
    wrong=deepcopy(rows);wrong[-1]["noise_seed"]=0
    with pytest.raises(ValueError):audit_plan_rows(plan,wrong)


def test_native_failure_is_valid_evidence_and_numerical_failure_is_unknown():
    data={"success":False,"failure_code":"COLLISION","time_s":2.,"energy_wh":.1,
          "final_error_m":1.,"final_speed_m_s":.1,"rms_tracking_error_m":.1,"max_tracking_error_m":.2,
          "saturation_fraction":0.,"usable_energy_wh":20.,"reference_time_s":10.,"contact":{"geom1":"rock"}}
    assert native_status(data)=="mission_failure"
    assert native_status(dict(data,failure_code="INVALID_STATE"))=="unknown"
    with pytest.raises(ValueError):native_status(dict(data,success=True,failure_code=None))
