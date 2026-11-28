# Does reliability change the choice of racing hardware?

For the 0.3 kg payload and 0.50 m opening, choosing hardware by training completion produced a **13-way tie among 20 eligible designs**. The fastest nominal design was one of those thirteen. It also recorded the most finishes among the frozen finalists on fresh scenarios, **38 of 40**, after its target lap duration increased from 4 to 8 seconds. This experiment supports keeping that hardware for this cell and changing its pace. Forty draws leave uncertainty about small differences between designs.

## What changed during selection

The speed-only search placed a 1700 KV motor/HQ5543 propeller, 2200 mAh battery and 120 mm arm frame first with a 4.066 s nominal lap. A different motor/propeller was just 0.00086 s behind on the same battery and frame. The two designs initially tied at zero finishes in five preliminary disturbed flights each.

After equal pace training, the first design finished 7/8 and the second finished 6/8. Twelve other designs matched the first design's 7/8. The fixed baseline, seventh by nominal speed, was among them. All thirteen leaders failed the same training draw, `train-1001`, with a gate-order error. Two nominally feasible designs recorded zero finishes across all four paces. Eight training draws separated some designs while giving the leaders identical completion records.

![Training finishes at each of four paces for all 20 eligible designs, ordered by nominal lap time](../results/reliable_hardware_v1/figures/training.png)

## What held up on fresh scenarios

| Hardware and pace | Target | Finishes | 95% Wilson interval | Median finished lap | Median estimated lap energy |
|---|---:|---:|---:|---:|---:|
| Nominal winner, original pace | 4.00 s | 7/40 | 9–32% | 4.08 s | 1.43 Wh |
| Nominal winner, trained pace | 8.00 s | 38/40 | 83–99% | 8.04 s | 0.72 Wh |
| Nominal rank 4, trained pace | 8.34 s | 36/40 | 77–96% | 8.38 s | 0.76 Wh |
| Fixed baseline, trained pace | 6.85 s | 33/40 | 68–91% | 6.90 s | 0.67 Wh |

**Effect of pace on the same hardware.** The nominal winner kept all seven original finishes and gained 31 more on the same 40 draws. On the seven draws where both paces finished, the trained pace took a median 3.96 s longer and used 0.73 Wh less estimated energy per lap.

**Effect of choosing different hardware.** The fixed baseline completed 33 draws, all of which the retimed nominal winner also completed. On those shared finishes the baseline was a median 1.14 s faster and used 0.044 Wh less estimated energy. The retimed nominal winner completed five additional draws. The closest finalist in completion count was nominal rank 4 at 36/40, two finishes behind. The other finalists spanned 28–36 finishes. The holdout measures plans selected in advance. Using it to select a new design would require another independent evaluation.

![Held-out completion intervals, lap times and estimated energy for all 13 finalists and the original-pace control](../results/reliable_hardware_v1/figures/holdout.png)

The result applies to this course, catalog, pace grid and simulated uncertainty distribution. Each design retained its nominal path and gains, so the comparison concerns hardware **with its own tuned plan**. Testing other payloads or openings, or training paths and controller gains under uncertainty, would answer broader questions.

## How the comparison worked

The task was an ordered gate race with a 0.3 kg payload and a 0.50 m opening. Of 27 catalog combinations, six failed the build stage and one failed the initial screen. All 20 remaining designs had a successful archived nominal plan from the same 32-proposal joint search. Nominal rank refers to the measured lap time of that plan. Ranks 1 and 2 were separated by less than a millisecond.

Each design kept its own archived path and controller gains. We tried four target lap durations by multiplying its original target by 1.0, 1.2, 1.5 and 2.0, with the existing 25 s cap. Each pace flew the same eight training scenarios (seeds 1001–1008). The simulator perturbed mass and inertia, thrust, motor lag, drag and horizontal wind while the controller used its nominal model. This tests hardware together with its nominally tuned behavior under the project's assumed disturbance distribution. [Perturbation model and original retiming protocol](validation_experiments.md)

For each design, the pace with the most completed laps advanced. The existing pace rule uses mean lap time among paces with eight completions and otherwise resolves equal counts with the smaller multiplier. A design with zero completions received no selected pace. Across hardware designs, we retained **every** tie for the highest training completion count. Lap time and energy were reported separately. A simulator error would leave a training selection unresolved.

We saved the finalist list and selected paces before running the 40 common holdout scenarios (seeds 3001–3040). These draws were fresh for this comparison, including both baseline designs. We also flew the nominal winner at its original pace on exactly those draws. Time and estimated energy medians in the figure use completed laps. Paired differences use only draws completed by both plans. Wilson intervals describe uncertainty for each fixed plan under the simulated distribution.

## Reproduction

The archive includes the scenario inputs, frozen plans, source and output checksums, each scored flight, per-pace training scores and paired holdout statistics. The 640 training flights include 96 reused flights (32 each for nominal ranks 1, 2 and 7) and 544 new flights. The 560 holdout flights are new. All 1,200 scored outcomes were known. The historic retiming archive was generated on macOS. The new runs used Windows and MuJoCo 4.0.0 with the same historical contact scorer. [Study archive](../results/reliable_hardware_v1/) · [Training selection](../results/reliable_hardware_v1/selection.json) · [Holdout statistics](../results/reliable_hardware_v1/holdout_summary.json)

Run from the repository root. Each command writes to a new directory.

```powershell
.\.venv\Scripts\python.exe -m task2drone.reliable_hardware --output runs/my_hardware_study --workers 4
.\.venv\Scripts\python.exe -m task2drone.reliable_hardware_plots runs/my_hardware_study --output runs/my_hardware_study/figures
```
