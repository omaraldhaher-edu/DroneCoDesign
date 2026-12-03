# Three drone co-design evaluations

## 1. Does choosing the hardware improve lap time?

**Result:** Across the 16 payload/opening combinations where a drone could finish, choosing the hardware reduced nominal lap time by a median **4.82%** versus the fixed reference drone. The gain ranged from **0% to 29.33%**.

The team checked 27 builds in each of 25 conditions. The fixed drone and each eligible alternative received the same 32 attempts to tune their flight plans. Nine conditions had no feasible build. In the graph, use the equally tuned fixed-drone comparison to judge the hardware gain. The comparison with the older tuning method also changes how much tuning was allowed. [Study details](joint_tuning_experiments.md)

![Lap-time comparisons across payloads and openings](../results/joint_tuning_v1/comparison.png)

## 2. How much speed does a bigger budget buy?

**Result:** On the open course, raising the spending cap from $210 to $240 allowed a $221.95 build to beat the $208.95 build by **0.416 s (9.5%)**. Raising the cap again to $300 bought **no faster lap on any of the four courses**. On the technical and restricted courses, the gain from $210 to $240 was under 0.005 s.

![Original and expanded pace results, with spending cap, winning build cost and measured lap times on each course](../results/bench_pace_grid_v1/budget_comparison.png)

Each eligible build tried the same 16 targets: 3.5 through 6.5 s in 0.25 s steps, plus 8, 10 and 12 s. The study ran 1,024 distinct simulated flights and reused each outcome across all caps that could afford it. All 12 original five-pace winning times reproduced within 0.000001 s. Both restricted-course winners used a 10 s target; intermediate targets near 10 s remain untested.

The earlier **4%** gain was a comparison between two specific battery variants. The **9.5%** gain compares the fastest designs found across the whole eligible catalog at each cap. [Winning parts and lap times](../results/bench_pace_grid_v1/winners.csv) · [Earlier battery comparison](../results/cost_lap_figures/open_course_cost.png) · [Original study](bench_experiments.md)

## 3. Do the selected parts change sensibly with the task?

**Result:** Under the same $300 cap, the optimizer selected a **1700 KV motor with a 5.5-inch propeller** for the 0.3 kg payload and 0.50 m opening. For the heavier 0.6 kg payload and wider 0.70 m opening, it selected a **7-inch propeller and its matching motor**.

The map shows which builds won as payload and opening changed. An asterisk means another design finished within **0.020 s**, so several cells support more than one competitive parts choice. These are simulated results, and the two examples change both payload and opening. [Hardware selections by condition](../results/joint_tuning_v1/cells.csv) · [Catalog measurements and assumptions](hardware_catalog.md)

![Hardware selection, lap time and feasibility across the payload and opening sweep](../results/joint_tuning_v1/payload_gap.png)
