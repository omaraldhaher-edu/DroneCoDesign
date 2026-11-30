# Pure-JAX quad dynamics vs. MJX

**Recommendation: use the pure-JAX dynamics (`sim/codesign_sim/jax_quad.py`) for RL training and the co-design loop.**
- It is about 100–300× faster than MJX per physics step at the same step size, and about 700× faster in simulated seconds when RK4 allows a larger step.
- It uses 10–20× less GPU memory and compiles in about 1 s instead of up to 76 s.
- Its trajectories stay within millimetres of MuJoCo's.
- Its gradients with respect to design parameters work directly.

Keep MuJoCo for rendering, the ROS 2 bridge, and as a reference to check the JAX model against.

All numbers were measured on an RTX 3070 Ti Laptop GPU (8 GB) with JAX 0.12 and MuJoCo/MJX 4.0, in float32 unless stated. Reproduce with:

```bash
cd sim && python bench_jax_vs_mjx.py all      # about 5 min; writes sim/results/jax_vs_mjx.json
```

## What was compared

Both backends run **the same JAX controller and reference trajectory**, and every environment has **its own design** (core mass × U(0.8, 1.25), arm length × U(0.8, 1.3)). Only the physics step differs:

- **MJX:** the general MuJoCo engine on the GPU, using the `implicitfast` integrator with dt = 2 ms.
- **Pure JAX:** one rigid body plus four lagged motor thrusts. The step is semi-implicit Euler (the same scheme MuJoCo uses) or RK4. Mass and inertia are computed analytically from the design, so they can be differentiated.

## 1. Speed and memory

Each run is 1,000 steps per environment, and the controller runs every step.

| Backend | Integrator, dt | Envs | Env-steps / s | Sim-seconds / s | Peak GPU mem | Compile |
|---|---|---:|---:|---:|---:|---:|
| MJX | implicitfast, 2 ms | 1,024 | 0.51 M | 1.0 k | 162 MB | 6.8 s |
| MJX | implicitfast, 2 ms | 4,096 | 0.95 M | 1.9 k | 179 MB | 9.1 s |
| MJX | implicitfast, 2 ms | 16,384 | 0.91 M | 1.8 k | 677 MB | 21.8 s |
| MJX | implicitfast, 2 ms | 65,536 | 0.92 M | 1.8 k | 2,680 MB | 75.8 s |
| JAX | Euler, 2 ms | 1,024 | 28.8 M | 58 k | 64 MB | 0.5 s |
| JAX | Euler, 2 ms | 4,096 | 94.1 M | 188 k | 97 MB | 0.5 s |
| JAX | Euler, 2 ms | 16,384 | 233 M | 467 k | 99 MB | 0.5 s |
| JAX | Euler, 2 ms | 65,536 | **306 M** | 613 k | 117 MB | 0.6 s |
| JAX | Euler, 2 ms | 262,144 | 291 M | 582 k | 198 MB | 1.3 s |
| JAX | RK4, 10 ms | 4,096 | 62.4 M | 624 k | 161 MB | 0.7 s |
| JAX | RK4, 10 ms | 65,536 | 136 M | **1.36 M** | 184 MB | 1.2 s |

- **MJX saturates at about 0.9 M steps/s from 4k environments up.** Memory then grows linearly: 2.7 GB at 65k environments, so about 150k is the limit on 8 GB.
- **Pure JAX saturates at about 300 M steps/s from 65k environments up,** and 262k environments fit in 200 MB.
- **RK4 at 10 ms (a 100 Hz policy) flies as accurately as Euler at 2 ms** (see section 2) with 5× fewer steps per simulated second.
- **These numbers use the cheap hand-written controller.** With a neural-network policy, policy inference and PPO updates become the bottleneck, so the physics stops being the limit and roughly 100× more of the GPU goes to learning.

## 2. Fidelity

The test flies the 16 s figure-eight (two laps, six gates). Everything else is compared against MuJoCo on the CPU with the same controller. Drag is off in all cases so that only the dynamics differ.

| Case | dt | RMS vs. MuJoCo | Max vs. MuJoCo | RMS tracking error | Gates passed |
|---|---|---:|---:|---:|---:|
| MuJoCo CPU (reference) | 2 ms | — | — | 13.2 cm | 8/8 |
| JAX Euler, inertia copied from MuJoCo | 2 ms | **0.6 mm** | 2.4 mm | 13.2 cm | 8/8 |
| JAX Euler, analytic inertia | 2 ms | 1.0 mm | 3.1 mm | 13.2 cm | 8/8 |
| JAX RK4 (200 Hz control) | 5 ms | 4.2 mm | 6.2 mm | 13.3 cm | 8/8 |
| JAX RK4 (100 Hz control) | 10 ms | 4.9 mm | 8.6 mm | 13.3 cm | 8/8 |
| JAX Euler (100 Hz control) | 10 ms | 14.9 mm | 22.1 mm | 13.4 cm | 8/8 |

- **The two engines agree to sub-millimetre accuracy.** The remaining 0.6 mm comes from MuJoCo tracking the body origin, about 3 mm below the centre of mass.
- **The analytic inertia** (box + rods + point masses) is within 1.1% of MuJoCo's exact geometry: diagonal 1.124/1.590/2.518 versus 1.136/1.602/2.542 × 10⁻³ kg m². Mass matches exactly.
- **Agreement with MuJoCo is not the same as matching a real drone.** Both share the same simplified physics; Phase 1 (motor curves, battery, drag) is what makes either one realistic.

## 3. Gradients for co-design

The loss is the mean squared tracking error over a 6 s rollout (3,000 steps), differentiated with respect to arm length, core mass and max thrust.

| | Pure JAX | MJX |
|---|---|---|
| Works out of the box | Yes | **No.** The constraint solver uses a `while_loop`, which reverse-mode autodiff can't go through. |
| Works with workarounds | — | Yes, with contact constraints disabled (no floor) |
| 1 s horizon (500 steps), one gradient | **0.074 s** | 0.67 s (9× slower), 9.6 s compile |
| 6 s horizon, one gradient | 0.38 s (forward pass alone: 0.08 s) | — |
| 6 s horizon, **256 designs at once** (vmap) | 0.41 s | — |
| Correctness (float64 vs. central finite differences) | Agrees to about 9 significant digits | — |

The gradient with respect to **max thrust is exactly 0**. On this gentle track the motors never saturate (hover is at 15% throttle), so the motor limit never comes into play. This is the main caveat of gradient-based design: gradients only see constraints that are currently active. Saturation, crashes and gate passes are all on/off events. Use gradients for local refinement or as features (plan, Phase 5.6), and keep a black-box optimizer (BO or CMA-ES) for the global search.

## 4. What you give up with pure JAX

| Lost | Impact | Mitigation |
|---|---|---|
| Contact physics (floor, gate frames) | Low. Racing only needs to know *that* a crash happened. | Geometric checks: `crashed()` tests the floor; gate frames become box-distance tests (still to write). |
| Rendering and viewer | Medium for debugging | Replay JAX trajectories in the MuJoCo model (set `qpos`, call `mj_forward`, render). |
| A second model to keep in sync | Medium. The two could drift apart. | `bench_jax_vs_mjx.py fidelity` is the regression test; run it whenever the dynamics change. |
| Engine-provided physics | None. Motor curves, battery, drag and latency must be hand-written in either case. | Write them in `jax_quad.py`, where they are explicit and differentiable. |
| Multi-body features (payloads, flexible arms) | Not needed for this project | — |

## Files

- `sim/codesign_sim/jax_quad.py`:
  - `QuadParams` and `QuadState`.
  - `params_from_design()` (analytic and differentiable) and `params_from_mujoco()` (for validation).
  - `step()` (Euler or RK4) and `crashed()`.
- `sim/codesign_sim/jax_control.py`: JAX ports of the controller and the figure-eight reference. `rate_controller(thrust, body_rates)` is the RL action interface.
- `sim/bench_jax_vs_mjx.py`: this benchmark. Raw results are in `sim/results/jax_vs_mjx.json`.
