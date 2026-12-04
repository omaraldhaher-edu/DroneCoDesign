# DroneCoDesign / Task2Drone

Task2Drone is a headless discrete hardware optimizer with exhaustive enumeration,
uniform random search, and categorical evolutionary search through one black-box
evaluator interface. It includes typed JSON contracts, vehicle assembly, cheap
feasibility checks, caching/logging, seeded comparisons, and a deterministic mock.
Synthetic fixture catalogs and a sourced EMAX/Tattu bench catalog are available.
The mock uses toy performance; MuJoCo measures simulated laps. Electrical energy,
frame properties and parts of the dynamics remain uncalibrated estimates.

Requires Python 3.11+. From the repository root:

The live cave evaluator flies MuJoCo from an unknown map using simulated range,
bearing and odometry measurements. It chooses continuous viewpoints and
clearance-checked trajectories during flight. The
[native cave study](docs/cave_live_experiments.md) compares all catalog designs
across three conditions and links to the FPV and range-demo evidence.
The [final presentation package](presentation/README.md) includes four paired
MuJoCo videos, the five-minute PowerPoint, and the team handouts.

Install `.[dev,sim,reports]` for the native study and renderer:

```sh
python -m task2drone.cave_live_study --output runs/my_native_cave --workers 8
python -m task2drone.cave_live_report runs/my_native_cave --case shaft_dark --budget 1250 --video
python -m task2drone.cave_live_search --case shaft_dark --budget 1250 --output runs/my_native_evolution
```

The historical `results/cave_v3/inspector.html` shows the earlier fast sensing
model and its separate native replays. See [cave fidelity and data](docs/cave_experiments.md).

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m task2drone.demo
python -m task2drone.optimize --method exhaustive --max-evaluations 128 --output runs/oracle
python -m task2drone.optimize --method evolutionary --population-size 4 --max-evaluations 16 --output runs/evolutionary
python -m pytest -q
```

The demo also runs directly from this directory with
`python3 -m task2drone.demo`, without installing anything. It prints JSON requests
and results for a feasible racing example and the same hardware under an
infeasible $200 budget. Save it with `python -m task2drone.demo > demo.json`.

The candidate selects one motor/prop/ESC pair type (used four times), one battery,
and one discrete X frame. A fixed avionics bundle contributes mass, power and
cost; payload contributes mass. Each evaluation returns separate time, energy,
mass, cost, success, signed constraints, failure details, and provenance.

- [Simulator contract](docs/simulator_contract.md): fields, units, JSON examples,
  toy equations, failure semantics, adapter boundary, and team questions.
- [Outer optimizer](docs/outer_optimizer.md): algorithms, fair budgets, benchmark
  commands, caching, reports, and loading a future simulator adapter.
- [Synthetic validation](docs/synthetic_validation.md): executed checks, exact
  commands, oracle designs and limited-budget comparison outcomes.
- [MuJoCo integration](docs/mujoco_integration.md): search simulated gate flights,
  compare to fixed hardware, replay the winner and understand model limitations.
- [Hardware catalog](docs/hardware_catalog.md): measured static motor/prop data,
  battery sources, voltage approximation and explicit assembly assumptions.
- [Payload delivery roadmap](docs/payload_delivery.md): narrow-passage experiments
  and the next delivery/planning environment.
- [Executed bench/track experiments](docs/bench_experiments.md): 36 searches,
  budget-dependent BOMs, pace sensitivity, comparison results and payload replay.
- [Payload/opening maps](docs/payload_gap_experiments.md): selected motor, battery
  and frame, feasible counts, near-ties and empty regions across payload/gap sweeps.
- [Research roadmap](docs/research_roadmap.md): remaining core goals, configurable
  tasks/environments, onboard perception, lighting and cooperative drone teams.
- [Joint inner optimization](docs/inner_optimization.md): hardware-specific gain,
  smooth trajectory/timing tuning, equal-capability baseline and exact-plan replay.
- [Joint tuning results](docs/joint_tuning_experiments.md): audited 25-cell sweep,
  equally tuned hardware baseline and 32-to-96-proposal convergence checks.
- [Frozen physical validation](docs/validation_experiments.md): perturbed native
  physics, model checks and conservative pace training with separate held-out tests.
- [Complete delivery](docs/delivery_experiments.md): pickup, payload transitions,
  ordered carry, delivery and return, including a saved playback.
- [Cave sensor catalog](docs/sensor_catalog.md): 2D/3D lidar, active depth and
  thermal bundles, installed mass/power/cost and estimated compute tiers.
- [Cave experiments](docs/cave_experiments.md): measured-map planning, sensor and
  compute co-design, complete failure records, native route verification and replay.
- [Next experiments](docs/next_experiments.md): reliable hardware search, onboard
  estimation/training, task configuration and cooperative transport.
- [Presentation outline](docs/presentation_outline.md): ten-minute story,
  supported claims, evidence paths and remaining limits.
- [Project roadmap](master_goal.md) and [original Step 1 assignment](promt.md).
- `task2drone/models.py`: contract models and strict JSON conversion.
- `task2drone/catalog.py`: tiny (8 combinations) and study (64 combinations)
  synthetic catalogs, JSON catalog loading, and vehicle assembly.
- `task2drone/evaluator.py`: the `TaskEvaluator` protocol.
- `task2drone/mock.py` and `task2drone/demo.py`: mock backend and runnable caller.
- `task2drone/evaluation.py`, `feasibility.py`, `search.py`: shared evaluation,
  screening, cache and exhaustive/random/evolutionary algorithms.
- `task2drone/optimize.py`, `benchmark.py`: CLI, experiments, BOMs, and CSV/JSON logs.
- `tests/`: contract, algorithms, budgets, caching, failure and integration tests.

Optimization uses no runtime third-party dependencies. Optional plotting uses
Matplotlib (`python -m pip install -e '.[reports]'`). Run a seeded budget sweep:

```sh
python -m task2drone.benchmark --max-evaluations 16 --population-size 4 \
  --optimizer-seeds 0 1 2 --evaluation-seeds 0 1 --validation-seeds 101 102 \
  --budgets-usd 300 400 500 --oracle --plots --output runs/comparison
```

Remove `--plots` to run entirely with the standard library. `--oracle` performs
extra full enumeration, billed separately from the equal per-search budgets.
Output directories must be new to protect existing experiments. All optimizer
outputs live under `runs/` (gitignored).

Optimize Alan's MuJoCo gate flight and watch the selected drone (install
`python -m pip install -e '.[dev,sim]'` first):

```sh
python -m task2drone.race --method exhaustive --output runs/my_mujoco_exhaustive
python -m task2drone.race --method evolutionary --optimizer-seed 7 --output runs/my_mujoco_evolutionary
python -m task2drone.race --catalog bench --method evolutionary --inner-mode joint \
  --inner-rollouts 32 --max-evaluations 12 --output runs/my_joint_evolutionary
python .venv/bin/mjpython -m task2drone.replay runs/my_mujoco_evolutionary/best_flight.json --seconds 60
```

`mjpython` is for the macOS interactive viewer. Use the bench catalog on a new
course, or run both methods across tracks, costs and centered payloads:

```sh
python -m task2drone.race --catalog bench --track restricted_figure8_v1 \
  --payload-mass-kg 0.3 --method exhaustive --max-evaluations 27 \
  --min-lap-time-s 4 --max-lap-time-s 12 --lap-time-step-s 2 \
  --output runs/my_payload_drone
python .venv/bin/mjpython -m task2drone.replay runs/my_payload_drone/best_flight.json --seconds 60

python -m task2drone.flight_study --budgets-usd 210 240 300 \
  --optimizer-seeds 0 7 --max-evaluations 8 --plots --output runs/my_track_study

python -m task2drone.payload_gap --workers 3 --plots --output runs/my_payload_gap_map

python -m task2drone.payload_gap --inner-mode joint --inner-rollouts 32 \
  --workers 3 --plots --output runs/my_joint_payload_gap_map
```

The study uses live CPU flights with separate complete-enumeration references
and independent empty caches. Multiple evolutionary seeds compare search
behavior; deterministic evaluator seeds do not establish flight robustness.

---

## Inner-loop simulator (MuJoCo / MJX)

### What it can do right now

- **Build a drone from design parameters.** `DroneDesign` (arm length, component masses, prop size, max thrust per motor, yaw torque coefficient, motor time constant) becomes a MuJoCo model. Mass and inertia are computed from the geometry.
- **Fly a race track.** A six-gate figure-eight track (18 m × 9 m, 1.5 m gates). A cascaded controller follows a smooth reference through every gate, and gate passes are detected and logged. The default 5" design (556 g, thrust-to-weight 6.6) completes laps at a 9 s lap time.
- **Render it.** Headless MP4 with three cameras (overview, chase, onboard FPV) plus a PNG snapshot, or an interactive 3D viewer.
- **Run thousands of drones on the GPU, each with its own design.** MJX steps a batch of quads where every environment has a different mass and arm length. Measured: 4,096 environments at about 0.8 M physics steps/s on an RTX 3070 Ti Laptop GPU, about 1,600× real time.
- **Talk ROS 2.** A ROS 2 Jazzy node publishes odometry, IMU, TF, the flown path, and gate markers for RViz. It accepts `(collective thrust, body rates)` commands, the same action interface the RL policy will use. 
- **Simulate with lean pure-JAX dynamics (prototype for training).** A one-rigid-body quad model in plain JAX runs about 300 M env-steps/s against MJX's 0.9 M on the same GPU. It tracks MuJoCo within about 1 mm over two laps, and gradients of lap performance with respect to design parameters (arm length, mass, ...) match finite differences. The full trade-off study is in [docs/jax_vs_mjx.md](docs/jax_vs_mjx.md).

### Why MuJoCo + MJX

The plan listed Aerial Gym, Isaac Lab, Flightmare, and a custom JAX/MuJoCo-MJX sim. We chose **MuJoCo 4.0 + MJX** because:

- Each parallel environment can have its own design parameters, which the co-design loop needs.
- It runs on an 8 GB laptop GPU and installs with pip.
- JAX makes differentiable simulation possible later (plan, Phase 5).

The other options were set aside for these reasons:

| Option | Why not (for now) |
|---|---|
| Isaac Lab | Recommends 16 GB or more of VRAM; WSL2 is not officially supported |
| Aerial Gym | Built on Isaac Gym Preview, which is deprecated |
| Flightmare | ROS 1 + Unity, no longer maintained |
| Gazebo + PX4 | Not GPU-parallel, so too slow for RL, but a good candidate for sim-to-real software-in-the-loop later |

**Update:** a general engine is more than a racing quad needs. A pure-JAX rigid-body model (`codesign_sim/jax_quad.py`) is about 100–300× faster than MJX with near-identical trajectories, so we plan to use it for RL training and the co-design loop. MuJoCo stays for rendering, ROS, and as the validation reference. See [docs/jax_vs_mjx.md](docs/jax_vs_mjx.md).

### Setup

Tested on **Ubuntu 24.04 (also under WSL2 on Windows 11) with Python 3.12**. Other Linux versions should work; macOS and native Windows should run the CPU parts but are untested.

```bash
git clone <REPO_URL>
cd <REPO_NAME>

python3 -m venv .venv          # Ubuntu: needs `sudo apt install python3-venv` first
source .venv/bin/activate
pip install -r sim/requirements.txt

# Only if you have an NVIDIA GPU (driver installed; under WSL2 the Windows driver is enough):
pip install "jax[cuda12]==0.12.0.1"
```

No sudo? Use [uv](https://docs.astral.sh/uv/) instead of `python3 -m venv`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r sim/requirements.txt
```

Check it works:

```bash
python -c "import mujoco, jax; print(mujoco.__version__, jax.devices())"
```

### Running

All commands are run from `sim/` with the venv active.

```bash
cd sim

# Headless video: writes videos/demo.mp4 and videos/demo.png
python render_demo.py                 # 16 s of flight; about 4-5 min on CPU rendering
python render_demo.py --seconds 6     # quick check (takeoff + speed-up take 5 s; first gate at ~4.3 s)

# Interactive 3D viewer (needs a display; WSLg works on Windows 11)
python render_demo.py --viewer

# Try another design
python render_demo.py --arm 0.15 --core-mass 0.6 --max-thrust 12 --out videos/heavy.mp4

# GPU batch: N drones, each with a different mass and arm length
python mjx_parallel_check.py --n 4096 --steps 500

# Pure-JAX vs MJX: speed, memory, fidelity, gradients (about 5 min; writes results/jax_vs_mjx.json)
python bench_jax_vs_mjx.py all
python bench_jax_vs_mjx.py fidelity       # about 30 s; run after any change to the dynamics
```

`render_demo.py` prints the design summary, the gates passed, and the final position. A healthy run of the default design prints `gates passed (8): [0, 1, 2, 3, 4, 5, 0, 1]`.

#### ROS 2 (optional)

Install ROS 2 Jazzy once. It needs sudo and takes 10–20 min:

```bash
bash sim/ros2/install_ros2_jazzy.sh
```

Then use two terminals, both with `source /opt/ros/jazzy/setup.bash` and the venv active, from `sim/`:

```bash
python ros2/quad_bridge.py --ros-args -p fpv_hz:=10.0     # terminal 1
rviz2 -d ros2/quad.rviz                                   # terminal 2

# Take over control (thrust 6 N, yaw rate 1 rad/s). Stop publishing and the autopilot resumes.
ros2 topic pub -r 50 /quad/cmd geometry_msgs/msg/TwistStamped "{twist: {linear: {z: 6.0}, angular: {z: 1.0}}}"
```

| Topic | Dir | Content |
|---|---|---|
| `/quad/odom` | out | `nav_msgs/Odometry`: world-frame pose, body-frame twist |
| `/quad/imu` | out | `sensor_msgs/Imu`: gyro + accelerometer |
| `/tf` | out | `world → base_link` |
| `/quad/path` | out | `nav_msgs/Path`: flown trail |
| `/quad/model`, `/track/gates` | out | `MarkerArray` for RViz |
| `/track/gates_passed` | out | `std_msgs/Int32`: index of each gate passed |
| `/quad/fpv/image_raw` | out | `sensor_msgs/Image`: only when `fpv_hz > 0` |
| `/quad/cmd` | in | `geometry_msgs/TwistStamped`: `linear.z` = collective thrust [N], `angular` = body rates [rad/s] |

### How the code fits together

The pipeline is design parameters → MuJoCo XML → simulation loop:

```
DroneDesign ──build_mjcf()──▶ MuJoCo model ──▶ QuadSim.step():  controller → 4 motor thrusts → mj_step (2 ms)
```

| File | What it does |
|---|---|
| `sim/codesign_sim/drone_model.py` | `DroneDesign` dataclass and `build_mjcf()`, which generates the scene (quad, gates, cameras). Motors are actuators with thrust + yaw reaction torque and a first-order lag; `ctrl` is per-motor thrust in N. Motor order: FR, BL, FL, BR. |
| `sim/codesign_sim/track.py` | Figure-eight path, gate placement, and a smooth time reference (takeoff, then speed ramp). Placeholder for a time-optimal reference. |
| `sim/codesign_sim/controller.py` | Cascaded controller. `position_controller` produces (thrust, body rates); `rate_controller` turns those into motor thrusts via the mixer. **The RL policy is meant to replace `position_controller`.** |
| `sim/codesign_sim/sim.py` | `QuadSim`: CPU sim loop, gate-pass detection, and an `external_action` hook (used by ROS, and later by the policy). |
| `sim/render_demo.py` | Video, snapshot, and interactive viewer. |
| `sim/mjx_parallel_check.py` | The GPU pattern for RL: per-environment design parameters, `vmap` + `lax.scan`. |
| `sim/codesign_sim/jax_quad.py` | Pure-JAX dynamics: `params_from_design()` (analytic, differentiable mass/inertia), `step()` (Euler or RK4), `crashed()`. Use with `jit`/`vmap`/`grad`. |
| `sim/codesign_sim/jax_control.py` | JAX ports of the controller and reference, used by both backends in the benchmark. |
| `sim/bench_jax_vs_mjx.py` | Trade-off benchmark; `fidelity` mode doubles as the regression test that the JAX model still matches MuJoCo. |
| `sim/ros2/` | ROS 2 bridge node, RViz config, install script. |

### Status and known limits

- **ROS 2 bridge not yet run end to end.** It compiles, but ROS wasn't tested yet.
- **Physics is simplified.** There is no battery model, no thrust-vs-RPM/voltage curves, and only MuJoCo's basic body drag (disabled in MJX, which doesn't support it with the `implicitfast` integrator). 
- **The controller is a hand-written stand-in**, not a racing policy.

#### Setup and rendering issues

- **Rendering in WSL2 falls back to CPU (llvmpipe)**, about 40 ms per 720p frame. Training doesn't render, so this only affects videos.
- **JAX can run out of GPU memory** when another program is using the GPU. Run with `XLA_PYTHON_CLIENT_PREALLOCATE=false`; `mjx_parallel_check.py` sets this for you.
- **On Linux, headless rendering uses `MUJOCO_GL=egl`.** It must be set before `import mujoco`; `render_demo.py` handles this.

### Next steps

1. **Phase 1:** a realistic motor/prop/battery/drag model and a parts database, plus sanity checks (hover throttle, thrust-to-weight, top speed, flight time).
2. **Phase 2:** PPO on the pure-JAX dynamics on the fixed design and track, with the action space `(collective thrust, body rates)`, benchmarked against a time-optimal reference.
