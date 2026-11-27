# Pickup, narrow-passage delivery and return

MuJoCo completed the full 300 g mission through both tested openings with the selected design and the fixed-hardware baseline. The best observed 0.43 m run finished in **22.302 s**, including all three hover dwells. Its 2.0 mm conservative crossing margin and failure on the 0.41 m holdout make the nominal demonstration a tight fit. [Recorded flight and dwell figure](../results/delivery_v1/delivery_0.43m.svg) · [22-second playback](../results/delivery_v1/replay_0.43m.mp4)

## Mission and physics

1. Take off from `(0, -3, 0.10)` m and fly to the pickup hover at `(0, -2.5, 2)` m.
2. After a qualifying pickup dwell, attach a centered, uniform 300 g cube. Fly to the technical figure-eight and pass gates **0–5** in order. Gate 2 defines the restricted square opening.
3. Brake smoothly to the distinct delivery hover at `(0, 0, 3.3)` m. After a qualifying delivery dwell, remove the cargo.
4. Fly unloaded to the home hover at `(0, -3, 1)` m. Complete the mission after the final qualifying dwell.

Each dwell requires consecutive 2 ms simulator samples within **0.20 m** of its goal and below **0.20 m/s** for **2 s**. The position tolerance is Euclidean and speed is the three-dimensional norm. The 40 s mission clock and energy estimator run from takeoff through the home dwell. A collision, out-of-order valid gate crossing, omitted gate, deadline, energy-reserve breach, or native-solver failure is recorded with its status and phase. The final return criterion is a hover at 1 m.

The cargo density assumption is **300 kg/m³**, giving a 0.10 m cube at 300 g. The loaded mass is the catalog-resolved dry vehicle plus the payload. The moments of the centered cube are added analytically about the common body-frame origin. During the loaded phase, the cube has MuJoCo collision geometry rigidly fixed to the airframe. The evaluator updates the native mass and inertia and the controller's corresponding parameters together. It keeps the vehicle pose, velocity, actuator state and integration time across the two transitions. The tested abstraction assumes instantaneous, impulse-free handoff at the two hover stations and a mechanically integrated cargo bay centered on the airframe. Full-state continuity and a payload-only floor contact are checked in native simulation. [Implementation](../task2drone/delivery.py) · [Regression checks](../tests/test_delivery.py)

Gate scoring uses forward plane crossings and a conservative sphere enclosing the rotating airframe and cube. The preflight check requires 5 mm of envelope clearance per side for a centered crossing. The measured crossing margin subtracts the observed off-center error. Native gate and floor contacts are checked at each integrated pose before scoring gates and dwells. Current and energy are estimated with the repository's bench-informed thrust/power model. The experiment uses one trip and a 10% battery reserve.

## Transfer experiment

The 0.43 m and 0.50 m cells each cover all 27 catalog combinations under the same $300 cost, 1.50 kg loaded mass, and 2.0 minimum thrust-to-weight limits. Each admitted design takes its own selected 32-rollout loaded racing plan from the same cell of the archived joint-tuning sweep. Delivery uses the transferred gains, feedforward, corner contraction and gate timing, adds the phase-specific reference legs and final braking ramp, and runs three common pace multipliers **1.00×, 1.20×, 1.40×** on the carry reference. The full-mission time ranks successful attempts, with estimated energy and catalog IDs as tie breakers. The fixed baseline uses exactly the same protocol. [Source traces](../results/joint_tuning_v1/trials.jsonl.gz) · [Delivery requests, outcomes and source IDs](../results/delivery_v1/trials.jsonl) · [Manifest](../results/delivery_v1/manifest.json)

| Gate 2 opening | Admitted out of 27 | Success with exact transferred pace | Success across three delivery paces | Fastest complete trip | Fixed-hardware trip |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.43 m | 12 | 7 | 9 | 22.302 s / 1.536 Wh | 22.514 s / 1.714 Wh |
| 0.50 m | 20 | 5 | 15 | 21.360 s / 2.340 Wh | 22.354 s / 1.532 Wh |

- **0.43 m.** The EMAX 2207 1700 Kv / HQ5.5×4.3 on the estimated 5-inch frame with the 1050 mAh pack used the exact transferred pace. It completed the trip 0.94% faster with 10.4% lower estimated energy than the fixed hardware. Cargo attached at 4.80 s, crossed gate 2 at 11.07 s, and detached at 16.90 s. The nominal reserve margin was 19.44 Wh. [Reproduced winning flight](../results/delivery_v1/winner_0.43m.json.gz)
- **0.50 m.** The EMAX 2207 1900 Kv / DAL5046 on the estimated 6-inch frame with the 2200 mAh pack used 1.20× its racing reference duration. It completed the trip 4.45% faster with 52.7% higher estimated energy than the fixed hardware. Its loaded mass was 1.112 kg and cost was $233.95. [Reproduced winning flight](../results/delivery_v1/winner_0.5m.json.gz)
- **Fixed hardware.** EMAX 2207 1900 Kv / DAL5046, 1300 mAh pack, and estimated 5-inch frame. Both cells selected its exact transferred pace. Loaded mass was 0.929 kg and cost was $208.95. [0.43 m replay](../results/delivery_v1/fixed_0.43m.json.gz) · [0.50 m replay](../results/delivery_v1/fixed_0.5m.json.gz)

The two cells used **96 delivery physics rollouts**, in addition to their **1,024 historical racing rollouts** and **four independent same-request replays**. Slower carry references rescued 12 designs across the two cells that failed at their exact transferred pace. Some slower attempts also failed by contact or gate order. Each result depends on its source controller and the three tested durations. The selected hardware represents a bounded transfer study in deterministic, rigid-body simulation.

The archived nominal cell summaries and all four replay outcomes reproduced exactly when contact scoring was updated to use integrated poses. The final manifest records the package-wide fingerprints before and after execution, including concurrent changes elsewhere in the repository.

## Frozen-plan checks

The 0.43 m winner and fixed baseline then ran three one-factor variants with their selected plans frozen. These six rollouts are accounted for separately. [Holdout requests and outcomes](../results/delivery_v1/holdout/holdouts.json)

| Variant | Winner | Fixed hardware |
| --- | --- | --- |
| 0.41 m opening | Gate order failure after missing gate 2 | Gate order failure after missing gate 2 |
| 350 g cargo, 0.43 m opening | Complete, 22.302 s / 1.628 Wh | Complete, 22.514 s / 1.813 Wh |
| Three 2.5 s dwells with 0.15 m and 0.15 m/s bounds | Complete, 23.802 s / 1.596 Wh | Complete, 24.014 s / 1.780 Wh |

The narrower holdout confirms sensitivity to opening width for both selected plans. The two other variants show these specific trajectories satisfy greater payload mass and stricter station acceptance in the model.

## Reproduce

Install the repository's `sim` and `reports` extras. Run from the repository root and choose a new output directory.

```bash
python -m task2drone.delivery_study --output runs/delivery_repeat --workers 3 --plots
python -m task2drone.delivery_study --holdout-from runs/delivery_repeat --output runs/delivery_holdout
python -m task2drone.delivery replay results/delivery_v1/winner_0.43m.json.gz
python -m task2drone.delivery replay results/delivery_v1/winner_0.43m.json.gz --video runs/delivery_repeat/replay.mp4
python -m pytest -q tests/test_delivery.py
```

The `alan-mujoco-4.0.0-delivery-v1` backend reads a versioned `EvaluationRequest` with an explicit resolved loaded vehicle, mission, density, dwell settings and flight plan. The catalog builder for these requests adds the cube moment to the unloaded vehicle. The replay files embed the original requests and results, phase events, and recorded pose, velocity, attitude, energy and cargo state. The replay command flies the original request again and compares it to the stored telemetry. The MP4 is a top-down playback of that telemetry.
