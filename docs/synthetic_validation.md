# Synthetic validation results

These experiments validate the outer optimizer implementation against the toy
evaluator. They do not establish real flight performance or a general ranking
of search algorithms. The project roadmap is in `master_goal.md`.

## Executed checks

- 86 pytest tests passed under Python 3.11, including the original contract
  suite, exhaustive optimum/proof checks, genetic crossover/mutation, finite-space
  termination, budget accounting, cold/warm caches, backend failures, repeated
  seeds, held-out failures, alternative objectives, and CLI integration.
- The original contract demo ran; JSON examples still reproduce the mock result.
- Packaging built and installed offline into a temporary directory; the installed
  package's exhaustive CLI ran outside the source checkout.
- `python3 -m compileall -q task2drone tests` and `git diff --check` passed.
- Both final benchmark studies ran all 27 searches (3 methods × 3 optimizer seeds
  × 3 hardware budgets), plus separate full oracles, fixed baselines and held-out
  validation. All per-search call caps were respected; algorithm caches started
  empty. PNG/SVG reports were generated with Matplotlib.

The host's default Python lacks pytest, and its Anaconda interpreter crashes on
pytest startup. The executed test command used existing pure-Python pytest
dependencies with the working Python 3.11 interpreter, without downloads:

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH=/opt/anaconda3/lib/python3.13/site-packages \
python3 -m pytest -q
```

After installing `.[dev]` into a normal environment, use `python -m pytest -q`.

## Study definition

Both studies use the 64-combination synthetic study catalog, a 16-call budget per
search, population size 4, optimizer seeds 0/1/2, evaluation seeds 0/1, and held-out
seeds 101/102. The mock is deterministic and does not use its seed to add noise.
At two seeds per candidate, 16 calls can evaluate at most eight uncached vehicles;
build/static screening is free. Scalar objective: minimum `time_s`.

```sh
MPLCONFIGDIR=/private/tmp/task2drone-matplotlib \
python3 -m task2drone.benchmark --max-evaluations 16 --population-size 4 \
  --optimizer-seeds 0 1 2 --evaluation-seeds 0 1 --validation-seeds 101 102 \
  --budgets-usd 300 400 500 --oracle --plots --output runs/racing_validation

MPLCONFIGDIR=/private/tmp/task2drone-matplotlib \
python3 -m task2drone.benchmark --path-length-m 8000 --max-time-s 1500 \
  --max-evaluations 16 --population-size 4 --optimizer-seeds 0 1 2 \
  --evaluation-seeds 0 1 --validation-seeds 101 102 \
  --budgets-usd 300 400 500 --oracle --plots --output runs/long_course_validation
```

Use new output paths when repeating the commands. The short racing course is
1000 m with a 180 s deadline. The long course is 8000 m with a 1500 s deadline.
All other mission defaults are unchanged. Full benchmark JSON/CSV, oracle/trial
histories, BOMs, held-out results, convergence and Pareto plots are in the named
`runs/` directories; generated runs are gitignored. The two final studies used
530 and 498 backend calls respectively, including separately charged oracle,
baseline and validation costs (1028 combined).

## Finite-space oracle results

| Course | Budget | Best propulsion / battery / frame | Actual cost | Minimum time |
| --- | ---: | --- | ---: | ---: |
| 1000 m | $300 | `pair_eco` / `battery_light` / `frame_micro` | $260 | 118.45 s |
| 1000 m | $400 | `pair_sport` / `battery_4s` / `frame_small` | $375 | 111.63 s |
| 1000 m | $500 | `pair_sport` / `battery_4s` / `frame_small` | $375 | 111.63 s |
| 8000 m | $300 | No feasible design in the catalog | — | — |
| 8000 m | $400 | `pair_endurance` / `battery_6s` / `frame_small` | $382 | 1028.33 s |
| 8000 m | $500 | `pair_sport` / `battery_6s` / `frame_small` | $410 | 957.08 s |

All oracles enumerated the complete catalog. The long-course $300 case reports
`infeasibility_proven=true`; the remaining cases report `optimality_proven=true`.
These proofs are limited to this synthetic model, catalog, and seed set.

The fixed `pair_eco` / `battery_4s` / `frame_small` baseline costs $295 and takes
134.06 s on the short course. The unrestricted short-course oracle is 16.73%
faster in this toy model. The fixed baseline fails the long-course energy limit.

## Limited-budget search outcomes

Values are mean best feasible time across optimizer seeds, in seconds; the count
in parentheses is the number of runs finding feasibility out of three. Means
exclude infeasible runs, so the success count is necessary to interpret them.
The exhaustive column here is a **truncated sorted scan**, distinct from the full
separately budgeted oracle above.

| Course | Budget | Exhaustive | Random | Evolutionary |
| --- | ---: | ---: | ---: | ---: |
| 1000 m | $300 | 118.45 (3/3) | 118.45 (3/3) | 118.45 (3/3) |
| 1000 m | $400 | 118.45 (3/3) | 116.18 (3/3) | 111.63 (3/3) |
| 1000 m | $500 | 118.45 (3/3) | 118.45 (3/3) | 118.45 (3/3) |
| 8000 m | $300 | — (0/3) | — (0/3) | — (0/3) |
| 8000 m | $400 | — (0/3) | 1028.33 (2/3) | 1028.33 (3/3) |
| 8000 m | $500 | — (0/3) | 1037.78 (3/3) | 1023.15 (3/3) |

Limited-budget search can miss a feasible design or the oracle even with correct
code. In particular, these methods did not reach the short-course $500 oracle
within the tested budget; the reports retain the gap. Increasing the available
hardware budget enlarges the feasible search space, so a fixed evaluation cap
does not imply the stochastic methods improve monotonically across budgets.

## Remaining project milestones

1. Implement the inner-team simulator adapter behind the chosen request/result
   contract and pass the existing contract/adapter tests.
2. Replace synthetic configurations with measured, compatible hardware and
   calibrate thrust, electrical and mass/inertia assumptions.
3. Run real fixed-hardware vs co-design studies with common evaluation budgets,
   multiple seeds, held-out validation, BOMs and simulator artifacts.
4. Add dedicated multiobjective search or TPE if those experiments justify them.

The single-objective outer optimizer and experiment harness are implemented;
real simulation, physical validation and course-project conclusions remain.
