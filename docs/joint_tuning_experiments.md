# Joint hardware, controller and trajectory experiment

This simulation-only checkpoint follows `master_goal.md`. The outer loop fully
enumerates 27 EMAX/Tattu/frame combinations at each of 25 payload/opening cells.
Each admitted vehicle gets the same bounded 32-proposal inner optimization of
pace, controller gains, gate timing and path shape. This is a finite-budget
comparison, not a proof of a continuous controller or trajectory optimum.

The sweep completed 675 candidate trials, 335 uncached backend requests and
6,048 physics tuning rollouts. Sixteen cells have successful designs; nine are
statically empty under the specified catalog, mass, cost and clearance limits.
All 0.30 m openings and all 1.0 kg payload cells are empty. The fixed baseline is
the 1900 KV/DAL5046 pair, 1300 mAh battery and 105 mm arm frame, using its own
identical 32-proposal optimization from the exhaustive trials.

Compared with that equally tuned fixed vehicle, median nominal time improvement
over the 16 feasible cells is 4.82%, with a range of 0–29.33%. Motor, battery and
frame choices now vary: the 0.6 kg/0.70 m case selects the 7-inch propulsion pair,
while some wide passages favor longer arms. Several winners are near ties.
These are nominal results; they do not establish robust or real-world superiority.

The older fixed-gain, six-pace grid has a median 43.51% slower-to-faster reduction
when replaced with the new protocol. This comparison changes behavior search
**and computation (6 versus 32 proposals)**, so it is not an equal-compute
algorithm comparison or an isolated hardware benefit.

![Nominal sweep comparison](../results/joint_tuning_v1/comparison.png)

## Convergence checks

Four selected vehicle/cell evaluations were extended to 96 proposals. Their
first 32 plans and outcomes exactly reproduce the original sweep, and all four
new winners reproduce directly without optimization.

| Payload / opening | Vehicle | 32 proposals | 96 proposals |
|---|---|---:|---:|
| 0 kg / 0.43 m | 1900 KV, 1300 mAh, 105 mm | 5.037 s | 4.662 s |
| 0 kg / 0.70 m | selected 120 mm frame | 3.160 s | 3.064 s |
| 0 kg / 0.70 m | fixed 105 mm frame | 3.494 s | 3.482 s |
| 0.8 kg / 0.35 m | 1900 KV, 1300 mAh, 105 mm | 9.343 s | 7.651 s |

The heavy narrow-gap improvement is still 18.1%, so 32 proposals have **not
converged**. Do not present the nominal hardware map as a settled design optimum.
The refinement is four evaluations (384 additional rollouts), not a complete
96-proposal catalog sweep. Independent disturbed evaluation and additional
budget sensitivity remain the next evidence requirements.

![Refinement convergence](../results/joint_refinement_v1/convergence.png)

## Reproduction and audit

`results/joint_tuning_v1` contains the compressed 675 raw trials, source catalog,
CSV/JSON summaries, figures, 16 reproduced flight artifacts and a verified exact
file/hash inventory. The original sweep predates generating-code fingerprints;
its manifest explicitly records that missing provenance separately from the
archive-time fingerprint. Refinements record matching start/end code hashes and
software versions. No measured hardware calibration is implied.

```sh
python -m task2drone.evidence results/joint_tuning_v1 --verify
python -m task2drone.payload_gap --inner-mode joint --inner-rollouts 32 \
  --payloads-kg 0 .3 .6 .8 1 --gaps-m .30 .35 .43 .50 .70 \
  --workers 3 --plots --output runs/my_joint_sweep
python -m task2drone.replay results/joint_refinement_v1/winners/case_2/best_flight.json --check
# macOS interactive viewer, after installing .[sim]:
python .venv/bin/mjpython -m task2drone.replay \
  results/joint_refinement_v1/winners/case_2/best_flight.json
```

The bounded inner optimizer uses simulation state feedback. Sensor-driven cave
navigation is a separate requested extension, not a capability of these racing
experiments. Presentation claims must retain that distinction.
