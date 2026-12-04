# DroneCoDesign

A task changes which drone is worth building. This simulation study compares discrete catalog hardware with a per-build tuned controller, continuous racing designs with a shared reinforcement-learning pilot, and sensor packages for exploring dark caves. The simulator measures mission completion and time. Electrical energy and parts costs are estimates.

**Start with the [12 slides presented in class](presentation/As-presented.pdf) and the [reproduction tutorial](docs/submission.md).** The tutorial maps each result to its code, saved evidence, rerun command, and limitations.

## Check the presentation numbers

From a terminal with Git and Python 3.11 or later:

```sh
git clone https://github.com/omaraldhaher-edu/DroneCoDesign.git
cd DroneCoDesign
python3 scripts/check_presentation.py
```

This reads the committed flight records and prints the presentation comparisons. It needs no Python packages, GPU, or account. To fly a vehicle again, follow the tutorial's MuJoCo replay or eight-flight cave experiment.

| Slides | Experiment | Result to check |
|---|---|---|
| 2–4 | Enumerate 27 hardware combinations and tune the controller and trajectory per eligible vehicle. | Across 16 feasible payload/opening conditions, hardware selection reduced median lap time by 4.82% relative to the equally tuned fixed build. |
| 5 | Compare three spending caps at the same 16 reference paces on four courses. | On the open course the best lap fell from 4.40 s to 3.98 s. No course improved from $240 to $300 at those paces. |
| 6–9 | Train a design-conditioned PPO racing pilot, then use CMA-ES to search four continuous hardware parameters. | On the 10-lap task, the speed design cut lap time by 9.8%. The efficiency design cut energy per lap by 53%. |
| 10–11 | Fly four sensor packages on the same airframe in two dark caves. | Planar lidar with thermal returned fastest in the flat cave (27.1 s). Two builds returned from the shaft, led by 3D lidar with thermal (36.0 s). |

**Watch the demonstrations:** [tuned controller and RL pilot on the same drone](docs/rl_inner_loop/media/race_r7.mp4), [four flights in the flat cave](results/presentation_caves/Flat%20Branch.mp4), [four flights in the shaft](results/presentation_caves/Vertical%20Shaft.mp4). GitHub also offers the raw files for download.

## Where the implementation lives

- [task2drone](task2drone) builds vehicles, checks constraints, searches the catalog, tunes racing trajectories, and runs sensor-driven cave exploration.
- [sim/codesign_sim](sim/codesign_sim) contains quadrotor dynamics and control. [rl](rl) contains the JAX racing environment, PPO training, CMA-ES and independent evaluation code.
- [tests](tests) exercises the catalog, optimizer, simulator adapters, native flight, sensing, and evidence contracts. Run `python -m pytest -q` after installing the tutorial's simulation dependencies.
- [Development guide](DEVELOPMENT.md) covers additional tasks, the interactive simulator, ROS integration, and earlier experiments. [Project roadmap](master_goal.md) records the original scope and its evolution.
