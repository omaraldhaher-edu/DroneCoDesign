# Three drone co-design evaluations

## 1. Does choosing the hardware improve lap time?

**Result:** Across the 16 payload/opening combinations where a drone could finish, choosing the hardware reduced nominal lap time by a median **4.82%** versus the fixed reference drone. The gain ranged from **0% to 29.33%**.

The team checked 27 builds in each of 25 conditions. The fixed drone and each eligible alternative received the same 32 attempts to tune their flight plans. Nine conditions had no feasible build. In the graph, use the equally tuned fixed-drone comparison to judge the hardware gain. The comparison with the older tuning method also changes how much tuning was allowed. [Study details](joint_tuning_experiments.md)

![Lap-time comparisons across payloads and openings](../results/joint_tuning_v1/comparison.png)

## 2. How much speed does a bigger budget buy?

**Result:** On the open course, the best lap was **6.086 s at a $210 cap**, **4.225 s at $240**, and **4.186 s at $300**. On the other three course conditions, raising the cap from $240 to $300 saved **zero additional time**.

The team tested three caps on each of four courses or load conditions, initially trying five target paces per eligible build. On the open course, trying finer paces for the battery finalists cut the apparent advantage of the $218.95 build over the $208.95 build from **31% to 4%**. The spending cap and the winning build’s actual price are different quantities. [Actual-cost and finer-pace graph](../results/cost_lap_figures/open_course_cost.png) · [Study details](bench_experiments.md)

![Best measured lap under each spending cap, with a separate panel for each course condition](../results/cost_lap_figures/budget_by_course.png)

## 3. Do the selected parts change sensibly with the task?

**Result:** Under the same $300 cap, the optimizer selected a **1700 KV motor with a 5.5-inch propeller** for the 0.3 kg payload and 0.50 m opening. For the heavier 0.6 kg payload and wider 0.70 m opening, it selected a **7-inch propeller and its matching motor**.

The map shows which builds won as payload and opening changed. An asterisk means another design finished within **0.020 s**, so several cells support more than one competitive parts choice. These are simulated results, and the two examples change both payload and opening. [Hardware selections by condition](../results/joint_tuning_v1/cells.csv) · [Catalog measurements and assumptions](hardware_catalog.md)

![Hardware selection, lap time and feasibility across the payload and opening sweep](../results/joint_tuning_v1/payload_gap.png)
