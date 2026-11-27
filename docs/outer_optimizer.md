# Outer optimizer: implementation and experiments

This implements the single-objective outer-loop path in `master_goal.md`.
Exhaustive, random and evolutionary algorithms select exactly three IDs: one
compatible motor/prop/ESC type used four times, a battery, and a discrete X frame.
The evaluator remains a replaceable black box. Synthetic results prove software
behavior, not UAV performance or the superiority of an algorithm.

## Run a search

Python 3.11+; optimization has no third-party runtime dependencies. From the repo:

```sh
python3 -m task2drone.optimize --method exhaustive --max-evaluations 128 --output runs/oracle
python3 -m task2drone.optimize --method random --optimizer-seed 7 --max-evaluations 16 --output runs/random
python3 -m task2drone.optimize --method evolutionary --optimizer-seed 7 \
  --population-size 4 --mutation-rate 0.25 --generations 100 \
  --max-evaluations 16 --output runs/evolutionary
```

Choose a new `--output` path each time. `--catalog study` (default) has 64
combinations; `--catalog tiny` preserves the original eight-combination seam
fixture. Use `--objective time_s` (default), `energy_wh`, or `cost_usd`.
`--cost-budget-usd`, `--path-length-m`, and `--max-time-s` configure the default
racing mission. `--mission FILE` loads a complete `MissionSpec` JSON and overrides
those three flags. `--catalog-json FILE` overrides the built-in catalog choice.

Custom catalogs use `SyntheticCatalog.to_json()` / `from_json()` with maps named
`propulsion_pairs`, `batteries`, `frames` and a `catalog_id`; each map uses stable
string IDs as keys. See the part dataclasses in `catalog.py` for fields/units.
No loader scrapes or validates real manufacturer claims. `study_catalog()` can
be exported to inspect the full schema:

```sh
python3 -c 'from task2drone.catalog import study_catalog; print(study_catalog().to_json())' > catalog.json
```

Each run writes:

| File | Contents |
| --- | --- |
| `problem.json` | Catalog snapshot, mission, settings, backend/fidelity, evaluation seeds and call cap |
| `run.json` | Search configuration, all trials and progress, counters and stop reason; parse with `OptimizationRun.from_json` |
| `summary.json` | Best candidate/mean raw metrics/BOM, feasibility and timing, completeness/proof status |
| `trials.jsonl` | One trial per line, including rejected builds, static screens, actual requests/results and per-trial call/cache/runtime counters |
| `pareto.json` | Nondominated visited feasible hardware for time/energy/cost; this does not implement NSGA-II |

If no feasible candidate exists or is found, best fields are null, not a penalty
or an infeasible winner. Every failed candidate remains in the history. Stopping
before any trial (e.g. a zero budget with no cached result) may omit `trials.jsonl`.
`enumeration_complete` identifies full coverage; `infeasibility_proven` distinguishes
an exhausted space with no feasible design from an unsuccessful limited search.

## Search algorithms

`DesignSpace` sorts string IDs and indexes the Cartesian product lazily. It does
not preallocate all hardware combinations. Memory is proportional to the axes
plus visited trials/cache entries. Invalid combinations remain visible as cheap
build rejections. This makes enumeration completeness auditable.

- **Exhaustive:** visit every combination in sorted order, subject to the same
  backend-call cap. Truncated enumeration is not an oracle. When every candidate
  is resolved/rejected and no backend timeout/failure leaves an unknown result,
  the best is proven over this finite model and configured evaluator seed set.
  This is not a guarantee over unseen stochastic seeds or real flight conditions.
- **Random:** uniform sampling without replacement using a sparse Fisher-Yates
  pool. No full product list is needed and no candidate is evaluated twice.
- **Evolutionary:** start with a random population, choose parents by tournaments
  of size 3, perform uniform crossover (default probability 0.9), mutate each
  categorical gene to another legal ID (default probability 0.25), and retain the
  best parents/offspring by elitist `(mu + lambda)` survival. Random immigrants
  (default probability 0.15) maintain exploration. After 24 duplicate offspring
  proposals, draw an unseen random candidate. This bounds retries when genes
  converge or the finite space is nearly exhausted. Population size, generation
  count, mutation and optimizer seed are CLI options; crossover/immigrant/
  tournament parameters are also configurable through `SearchConfig` in Python.

All algorithms stop on exhausted space, insufficient budget for the next whole
seed batch, or (evolutionary only) the generation limit. Genetic search has no
promise of finding the oracle at a limited budget. If any algorithm happens to
visit the complete space without unknown outcomes, the same finite-space proof
applies. The proof flags never imply calibrated hardware or physics.

## Feasibility and objective handling

`EvaluationService` owns the shared evaluation path:

1. Snapshot the catalog, mission and settings.
2. Build hardware; preserve unknown IDs/voltage/clearance rejections with codes.
3. Screen budget, mass, thrust/weight and conservative peak power supply limits.
4. Construct one request per evaluator seed, check full-batch budget, then use
   cached results or call the backend. Validate returned models/provenance/mass/
   cost, and reject a claimed success whose raw time/energy exceed mission limits.
   Known backend failures must already be structured by the adapter;
   programming errors propagate to the caller.
5. Log raw metrics, signed residuals, failures, requests, provenance and runtime.

`g(x) <= 0` remains feasible. A candidate is eligible as best only if **every**
evaluation seed returns `status=ok`, mission `success=true`, and no positive
residual. Its scalar objective is the arithmetic mean of the selected metric.
Time/energy/cost/mass stay separate in the stored data.

Genetic selection ranks feasible designs before infeasible ones, using the mean
objective. Infeasible designs rank by mean positive **dimensionless** residuals,
divided by the corresponding mission or physical limit. A task failure lacking
numeric residuals adds 1; an unknown backend constraint contributes 1 if violated
rather than mixing an unrecognized unit into the sum. Backend timeout/failure
comes after normal infeasibility; unbuildable hardware comes last. String IDs
break exact ties deterministically. This is a search ordering, not a replacement
for the raw evaluation result or a fabricated mission reward.

## Evaluation budgets, seeds and caching

`--optimizer-seed` controls proposal randomness. `--evaluation-seeds 0 1 2`
controls backend repetitions; optimizer randomness cannot change these seeds.
One **uncached backend request** costs one evaluation. Thus a 16-call cap with
two evaluator seeds can evaluate at most eight uncached hardware candidates.
Cheap screens/build rejections and cache hits are free. A candidate's entire
uncached repetition batch must fit before any new call starts. There can be unused
budget smaller than a batch; reports state actual calls, not just the cap.

All runs cache in memory. Optional persistence:

```sh
python3 -m task2drone.optimize --method evolutionary --max-evaluations 16 \
  --cache runs/cache.jsonl --output runs/first
python3 -m task2drone.optimize --method exhaustive --max-evaluations 0 \
  --cache runs/cache.jsonl --output runs/cached_replay
```

The cache contains full request/result JSONL rows, validated on load, keyed by
normalized SHA-256 over every request field (resolved physics, IDs, model version,
mission/constraints, evaluator seed, backend/fidelity, inner settings, schema).
It isolates changed inputs. Backend implementation changes require a new backend
tag. Failures/timeouts are retained too; use a fresh cache to retry a transient
failure. This is a single-process append cache, not a concurrent database or
optimizer-state checkpoint. Corrupt/conflicting entries cause a clear error.

Warm-cache runs are useful for work reuse and explicitly report hits/calls. They
are inappropriate for measuring an algorithm against a cold-cache competitor.
Benchmarks create independent empty caches for every method/optimizer seed.

## Compare methods, budgets, and fixed hardware

```sh
python3 -m task2drone.benchmark --max-evaluations 16 --population-size 4 \
  --optimizer-seeds 0 1 2 --evaluation-seeds 0 1 --validation-seeds 101 102 \
  --budgets-usd 300 400 500 --oracle --output runs/comparison
```

The harness runs all three methods with identical catalogs, missions, evaluator
seeds/settings, and per-search call caps, separately for each hardware budget.
The fixed baseline defaults to `pair_eco battery_4s frame_small` and can be changed
with `--baseline PAIR BATTERY FRAME`. It receives the **same** inner evaluator
and settings as co-design. The mock has no real controller/trajectory optimization;
real control-only vs co-design claims require an inner optimizer on both arms.

`--oracle` explicitly spends a separate full-enumeration budget per hardware
budget, to report objective gaps. `--validation-seeds` evaluates the frozen winner
of each search plus the fixed baseline on disjoint held-out seeds, without using
those results for selection. Baseline/oracle/validation costs are separately
accounted and included in total backend calls; they are not hidden inside or
deducted from the equal search budgets. A failed held-out finalist stays failed;
the harness does not switch to another design based on held-out outcomes.

`benchmark.json` includes the complete study definition, per-run summaries,
population mean/SD of best feasible outcomes (reporting the number of runs with
feasibility), baseline trials, oracle summaries, held-out results, and total cost.
`comparison.csv` and `convergence.csv` expose tabular measurements. Per-run
subdirectories contain full trial/progress JSON and visited Pareto sets; oracle
histories are stored separately. Runtimes vary; fixed seeds reproduce proposals
and mock results, not measured wall-clock values.

To test a longer course through the same contract:

```sh
python3 -m task2drone.benchmark --path-length-m 8000 --max-time-s 1500 \
  --max-evaluations 16 --population-size 4 --optimizer-seeds 0 1 2 \
  --budgets-usd 300 400 500 --oracle --output runs/long_course
```

Optional plots use Matplotlib, kept outside the core dependency set:

```sh
python3 -m pip install -e '.[reports]'
python3 -m task2drone.benchmark --population-size 4 --max-evaluations 16 \
  --oracle --plots --output runs/plotted_comparison
```

Reports save PNG and SVG for convergence vs actual evaluator calls, hardware
budget vs selected objective, and a visited time/energy frontier colored by cost.
The frontier uses only the largest-budget mission's feasible points, never merges
incompatible budget constraints, and is not claimed complete unless enumerated.

## Replace the mock

The Python API accepts any `TaskEvaluator`:

```python
service = EvaluationService(catalog, mission, RealSimulatorAdapter(),
                            max_evaluations=100, evaluation_seeds=(0, 1, 2),
                            backend="team-simulator-v1", fidelity="simulation")
run = optimize(service, SearchConfig(method="evolutionary", optimizer_seed=7))
```

CLI equivalent (the factory is a no-argument callable):

```sh
python3 -m task2drone.optimize --evaluator my_adapter:create_evaluator \
  --backend team-simulator-v1 --fidelity simulation --settings-json inner_settings.json \
  --method evolutionary --max-evaluations 100 --output runs/real_simulator
```

Return the chosen request's provenance using `provenance(request)` from
`task2drone.provenance`. Keep raw mass/cost consistent with resolved hardware;
expose dynamic consumptions separately. Adapters translate the diagonal inertia,
centered COM, electrical parameters and error conventions to their own engine.
See `simulator_contract.md` for the exact field/coordinate conventions and porting
checklist. No optimizer module imports ROS or an inner solver.

Remaining work to establish the project goal is real simulator integration,
measured catalog/model calibration, and real fixed-hardware/co-design studies.
Dedicated NSGA-II/TPE algorithms, hypervolume, parallel dispatch and distributed
cache/checkpointing are later extensions, not implied by visited Pareto analysis.
