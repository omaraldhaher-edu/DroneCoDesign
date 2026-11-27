# Cave navigation and search, v3

The v3 search controller acquired and confirmed the simulated rescue marker in 24 of 24 development flights. It returned to the entrance in 23. These flights use layout seeds 1–8, which exposed failures in v2 and informed this revision. They are development evidence. Fresh frozen-policy validation is a separate experiment.

## Controller

The search policy receives measured occupancy, the estimated pose, camera observations and its travel history. It ranks stations reachable through observed free space after inflating rock measurements by the vehicle envelope and 0.025 m planning clearance. Cardinal breadth-first distances measure travel effort. A local window groups neighboring frontier cells and counts measured free cells awaiting camera inspection. Clearance and altitude changes also affect the score. The selected station persists until the controller reaches it or loses its route.

For each usable thermal or RGB acquisition, sampled rays within its actual heading, field of view and modeled detection range update a separate image-coverage grid. Unknown and occupied measurements stop the projection. A low-light RGB image still costs time and power. Its absence of a detection supplies no coverage credit. Missing coverage is a planning heuristic. The model does not segment real images, and a projected camera ray cannot certify that a human would be recognizable.

Both strategies acquire at stopped waypoints. The adaptive panorama strategy uses a shared physical sweep initially, after a 2.1 m displacement since the previous sweep, or when recovering from a blocked plan. A finite-field depth camera acquires eight range frames on a sweep. Rescue also bills eight recognition frames. A 360° lidar needs one scan, and co-mounted sensors share a single 360° rotation. Survey navigation collects no recognition frames. Each ranging modality, recognition channel and odometry have independent seeded noise streams.

Bearing-only observations guide approach from observed free stations. Multiple views can triangulate a position when the rays give a sufficiently conditioned estimate with low residual. The fixed imager remains pointed toward the observed direction or estimated marker during approach. For bearings near the vertical image border, the controller takes shorter translations and reacquires each time. This lets a level vehicle inspect the narrow interval in which an elevated marker can satisfy both the field-of-view and image-size thresholds. The model charges each acquisition and movement. It exports a bearing and confirmation flag without an imager range measurement.

Straight observed cardinal segments can combine up to three ordinary cell moves into one stopped translation. Each segment still uses the acceleration, cruise, power and contact model. Return first tries a measured free path to the entrance. If the voxel-center path disconnects, a half-voxel horizontal search tries to rejoin an earlier flown station on the same plane. Its nodes and intervening segment midpoints must clear measured occupied voxel boxes by the planning radius. The same motion collision check remains active on the resulting route. The algorithm can fail when estimated pose, measured obstacles or missing observations leave insufficient clearance.

The 2D lidar still extrudes planar observations over the body envelope and cannot plan a climb. Volumetric depth and lidar keep their catalog fields of view. Localization uses noisy integrated displacement. Navigation receives a survey waypoint, and rescue exploration receives the known entrance. The cave generator and the imager simulator know the true marker coordinates.

## Equal behavior and training budgets

Each statically admitted design tries four fixed behavior proposals, combining 0.8 and 1.3 m/s cruise limits with forward and adaptive panoramic scanning. Every proposal flies on the same training observation seeds 0, 17 and 29 for the standard seed-zero request, for 12 fast-model rollouts per design. One shared behavior is selected for that hardware. The ranking first maximizes completions, then minimizes mean successful time and energy. Among proposals with zero completions it selects greatest mean distance followed by least mean energy. A design passes only when one behavior completes all three flights. Reported time and energy are means over that behavior's three trials. The saved representative route is one flight and carries its own seed and metrics.

## Development results

Every row uses the 2207/5046 propulsion pair, 1300 mAh battery, estimated 5-inch frame, lightweight compute and a 1.3 m/s cruise setting. Each pairs layout seeds 1–8 with observation seeds 101–108, translational odometry noise of 0.004 m, and a 1.05 m opening. Rescue has a 240 s limit, and survey navigation has 160 s. Dark illumination is 0.01 lux and bright is 100 lux. Time and energy are medians among completed flights.

| Task | Range and recognition | Strategy | Completed | Time (s) | Energy (Wh) | Failed layout seeds |
|---|---|---|---:|---:|---:|---|
| Dark branch rescue | C1 and Lepton | Adaptive panorama | 8/8 | 76.57 | 4.10 | None |
| Dark branch rescue | D455 and Lepton | Adaptive panorama | 8/8 | 83.31 | 4.61 | None |
| Bright branch rescue | C1 and avionics RGB | Adaptive panorama | 7/8 | 68.21 | 3.60 | 6, no observed return route |
| Dark vault navigation | D455 | Forward | 6/8 | 19.33 | 1.19 | 4 and 7, no observed route |
| Dark branch navigation | C1 | Forward | 8/8 | 15.74 | 0.86 | None |

These groups test the measured-map controller at fixed hardware. They do not estimate calibrated probabilities or compare independently optimized hardware. On the same 40 development flights with coarse-grid return alone, C1/Lepton and D455/Lepton completed 6/8 and 7/8 respectively. The finer measured clearance search recovered those three dark returns. It still failed to return the RGB-equipped vehicle on layout 6. All 40 elapsed times equal the sum of sensor, turn and motion time to within numerical roundoff.

## Reproduce

Run the focused regression suite from the repository root.

```sh
python -m pytest -q tests/test_cave_navigation.py tests/test_cave.py
```

Run the fixed development matrix with the same v3 source and NumPy environment.

```python
from statistics import median

from task2drone.catalog import build_vehicle
from task2drone.cave import CaveBehavior, cave_catalog, cave_mission, run_cave
from task2drone.cave_world import CaveSpec
from task2drone.models import CandidateDesign

cases = [
    ("rescue", "branch", "lidar_2d_thermal", "panorama", .01),
    ("rescue", "branch", "depth_thermal", "panorama", .01),
    ("rescue", "branch", "lidar_2d", "panorama", 100.),
    ("navigate", "vault", "depth", "forward", .01),
    ("navigate", "branch", "lidar_2d", "forward", .01),
]
for task, layout, bundle, strategy, lux in cases:
    candidate = CandidateDesign("emax_2207_1900_dal5046", "tattu_1300_6s",
                                f"estimated_5in~{bundle}~lightweight")
    flights = []
    for seed in range(1, 9):
        spec = CaveSpec(task=task, layout=layout, illumination_lux=lux,
                        seed=seed, odometry_noise_m=.004,
                        max_time_s=240. if task == "rescue" else 160.)
        vehicle = build_vehicle(candidate, cave_mission(spec), cave_catalog())
        flights.append(run_cave(vehicle, spec, CaveBehavior(1.3, strategy), 100+seed))
    completed = [f for f in flights if f["success"]]
    failures = [(i, f["failure_code"]) for i, f in enumerate(flights, 1) if not f["success"]]
    print(task, layout, bundle, len(completed), failures,
          median(f["time_s"] for f in completed), median(f["energy_wh"] for f in completed))
```
