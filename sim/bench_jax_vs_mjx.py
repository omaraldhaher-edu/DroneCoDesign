"""Pure-JAX quad dynamics vs. MJX: speed, memory, fidelity and gradients.

    python bench_jax_vs_mjx.py all                       # full report -> results/jax_vs_mjx.md
    python bench_jax_vs_mjx.py fidelity                  # pure JAX vs MuJoCo on the 16 s figure-eight
    python bench_jax_vs_mjx.py throughput --backend jax --n 16384 [--integrator rk4 --dt 0.01]
    python bench_jax_vs_mjx.py grad [--x64]              # d(tracking loss)/d(design)

Both backends run the identical JAX controller and reference, with N drones that each
have their own design (core mass x U(0.8,1.25), arm length x U(0.8,1.3)).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
if "--x64" in sys.argv:
    os.environ["JAX_ENABLE_X64"] = "1"

import jax
import jax.numpy as jnp
import numpy as np

from codesign_sim.drone_model import DroneDesign, build_mjcf
from codesign_sim.jax_control import controller, reference
from codesign_sim.jax_quad import (QuadState, design_dict, initial_state, params_from_design,
                                   params_from_mujoco, step)

START = (0.0, -3.0, 0.1)
HERE = Path(__file__).resolve().parent


def _peak_mem_mb():
    try:
        st = jax.devices()[0].memory_stats() or {}
        return round(st.get("peak_bytes_in_use", 0) / 2**20, 1)
    except Exception:
        return None


def _design_batch(n, seed=0):
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    return (jax.random.uniform(k1, (n,), minval=0.8, maxval=1.25),
            jax.random.uniform(k2, (n,), minval=0.8, maxval=1.3))


def _params_for(ms, ar, base=None):
    base = base or design_dict(DroneDesign())
    d = dict(base)
    d["core_mass"] = base["core_mass"] * ms
    d["arm_length"] = base["arm_length"] * ar
    return params_from_design(d)


# =========================================================================== throughput
def throughput(backend, n, steps, integrator, dt):
    ms, ar = _design_batch(n)
    params = jax.vmap(_params_for)(ms, ar)          # controller's knowledge of each design
    start = jnp.array(START)

    if backend == "jax":
        s0 = jax.vmap(lambda _: initial_state(START))(jnp.arange(n))

        def env_step(prm, carry, t):
            s, yaw = carry
            u, yaw = controller(prm, s, reference(t, start), yaw)
            return step(prm, s, u, dt, integrator), yaw

        carry0 = (s0, jnp.zeros(n))
        model_args = params
    else:
        import mujoco
        from mujoco import mjx

        m = mujoco.MjModel.from_xml_string(build_mjcf(DroneDesign(), None, start_pos=START))
        m.opt.density = 0.0
        m.opt.viscosity = 0.0
        m.opt.timestep = dt
        mx = mjx.put_model(m)
        quad = m.body("quad").id

        def make_model(ms_i, ar_i):
            return mx.replace(body_mass=mx.body_mass.at[quad].multiply(ms_i),
                              body_inertia=mx.body_inertia.at[quad].multiply(ms_i),
                              site_pos=mx.site_pos.at[:4, :2].multiply(ar_i))

        d0 = mjx.make_data(mx)
        d0 = d0.replace(qpos=d0.qpos.at[:3].set(jnp.array(START)))
        data0 = jax.tree_util.tree_map(
            lambda x: jnp.broadcast_to(x, (n,) + x.shape) if hasattr(x, "shape") else x, d0)

        def env_step(args, carry, t):
            prm, ms_i, ar_i = args
            d, yaw = carry
            s = QuadState(p=d.qpos[:3], v=d.qvel[:3], q=d.qpos[3:7], w=d.qvel[3:6], f=d.act)
            u, yaw = controller(prm, s, reference(t, start), yaw)
            return mjx.step(make_model(ms_i, ar_i), d.replace(ctrl=u)), yaw

        carry0 = (data0, jnp.zeros(n))
        model_args = (params, ms, ar)

    vstep = jax.vmap(env_step, in_axes=(0, 0, None))

    @jax.jit
    def rollout(args, carry):
        def body(c, i):
            return vstep(args, c, i * dt), None
        c, _ = jax.lax.scan(body, carry, jnp.arange(steps))
        return c

    t = time.perf_counter()
    out = rollout(model_args, carry0)
    jax.block_until_ready(out)
    compile_s = time.perf_counter() - t
    t = time.perf_counter()
    out = rollout(model_args, carry0)
    jax.block_until_ready(out)
    run_s = time.perf_counter() - t
    sps = n * steps / run_s
    return dict(backend=backend, integrator=integrator if backend == "jax" else "implicitfast",
                dt=dt, n=n, steps=steps, compile_s=round(compile_s, 2), run_s=round(run_s, 3),
                env_steps_per_s=round(sps), sim_s_per_s=round(sps * dt), peak_mem_mb=_peak_mem_mb(),
                device=str(jax.devices()[0]))


# =========================================================================== fidelity
def _count_gates(traj, gates):
    """Same rule as QuadSim._check_gates, applied to a stored trajectory."""
    passed = []
    for i, g in enumerate(gates):
        nrm = np.array([np.cos(g.yaw), np.sin(g.yaw), 0.0])
        rel = traj - np.asarray(g.pos)
        side = np.sign(rel @ nrm)
        lateral = rel - np.outer(rel @ nrm, nrm)
        inside = np.max(np.abs(lateral), axis=1) < g.inner / 2
        hits = np.where((side[:-1] < 0) & (side[1:] > 0) & inside[1:])[0] + 1
        passed += [(int(k), i) for k in hits]
    return [i for _, i in sorted(passed)]


def _jax_traj(params, integrator, dt, T):
    start = jnp.array(START)
    steps = int(round(T / dt))

    @jax.jit
    def run(prm):
        def body(c, i):
            s, yaw = c
            ref = reference(i * dt, start)
            u, yaw = controller(prm, s, ref, yaw)
            s = step(prm, s, u, dt, integrator)
            return (s, yaw), (s.p, reference((i + 1) * dt, start)[0])
        _, (ps, refs) = jax.lax.scan(body, (initial_state(START), jnp.zeros(())), jnp.arange(steps))
        return ps, refs

    run(params)[0].block_until_ready()
    t = time.perf_counter()
    ps, refs = run(params)
    ps.block_until_ready()
    return np.asarray(ps), np.asarray(refs), time.perf_counter() - t


def fidelity(T=16.0):
    from codesign_sim.sim import QuadSim

    sim = QuadSim(start=START)
    sim.model.opt.density = 0.0      # pure-JAX cases below are run drag-free too
    sim.model.opt.viscosity = 0.0
    dt0 = sim.model.opt.timestep
    n = int(round(T / dt0))
    traj = np.zeros((n, 3))
    t = time.perf_counter()
    for k in range(n):
        sim.step(1)
        traj[k] = sim.data.qpos[:3]
    mj_wall = time.perf_counter() - t
    t_mj = dt0 * np.arange(1, n + 1)
    gates = sim.track.gates

    p_mj = params_from_mujoco(sim.model)
    p_an = params_from_design(design_dict(sim.design))
    rows = [dict(case="MuJoCo CPU (reference)", dt=dt0, rms_vs_mujoco=0.0, max_vs_mujoco=0.0,
                 rms_tracking=None, gates=sim_gates(sim), wall_s=round(mj_wall, 2))]
    ref_mj = None
    for name, prm, integ, dt in [
        ("JAX Euler, MuJoCo inertia", p_mj, "euler", 0.002),
        ("JAX Euler, analytic inertia", p_an, "euler", 0.002),
        ("JAX RK4 dt=5 ms (200 Hz ctrl)", p_an, "rk4", 0.005),
        ("JAX RK4 dt=10 ms (100 Hz ctrl)", p_an, "rk4", 0.010),
        ("JAX Euler dt=10 ms (100 Hz ctrl)", p_an, "euler", 0.010),
    ]:
        ps, refs, wall = _jax_traj(prm, integ, dt, T)
        tt = dt * np.arange(1, len(ps) + 1)
        mj_at = np.stack([np.interp(tt, t_mj, traj[:, a]) for a in range(3)], 1)
        diff = np.linalg.norm(ps - mj_at, axis=1)
        ok = np.all(np.isfinite(ps))
        rows.append(dict(case=name, dt=dt,
                         rms_vs_mujoco=round(float(np.sqrt(np.mean(diff**2))), 4) if ok else None,
                         max_vs_mujoco=round(float(diff.max()), 4) if ok else None,
                         rms_tracking=round(float(np.sqrt(np.mean(np.sum((ps - refs)**2, 1)))), 4) if ok else None,
                         gates=_count_gates(ps, gates) if ok else "diverged",
                         wall_s=round(wall, 3)))
        if name.startswith("JAX Euler, MuJoCo"):
            ref_mj = refs
    # MuJoCo's own tracking error, against the same reference samples
    rows[0]["rms_tracking"] = round(float(np.sqrt(np.mean(np.sum((traj - ref_mj)**2, 1)))), 4)

    inertia = dict(
        mass_mujoco=round(float(p_mj.mass), 5), mass_analytic=round(float(p_an.mass), 5),
        J_diag_mujoco=[float(f"{x:.4e}") for x in np.diag(np.asarray(p_mj.J))],
        J_diag_analytic=[float(f"{x:.4e}") for x in np.diag(np.asarray(p_an.J))],
    )
    return dict(T=T, rows=rows, inertia=inertia)


def sim_gates(sim):
    return [i for _, i in sim.gates_passed]


# =========================================================================== gradients
KEYS = ("arm_length", "core_mass", "max_thrust")


def grad_bench(T=6.0, dt=0.002, n_designs=256):
    base = design_dict(DroneDesign())
    x0 = jnp.array([base[k] for k in KEYS])
    start = jnp.array(START)
    steps = int(round(T / dt))

    def loss(x):
        d = dict(base)
        d.update({k: x[i] for i, k in enumerate(KEYS)})
        prm = params_from_design(d)

        def body(c, i):
            s, yaw, acc = c
            ref = reference(i * dt, start)
            u, yaw = controller(prm, s, ref, yaw)
            s = step(prm, s, u, dt)
            return (s, yaw, acc + jnp.sum((s.p - reference((i + 1) * dt, start)[0])**2)), None

        (s, _, acc), _ = jax.lax.scan(body, (initial_state(START), jnp.zeros(()), jnp.zeros(())),
                                      jnp.arange(steps))
        return acc / steps

    g = jax.jit(jax.value_and_grad(loss))
    t = time.perf_counter()
    val, grad = g(x0)
    jax.block_until_ready(grad)
    compile_s = time.perf_counter() - t
    t = time.perf_counter()
    val, grad = g(x0)
    jax.block_until_ready(grad)
    grad_s = time.perf_counter() - t
    f = jax.jit(loss)
    f(x0).block_until_ready()
    t = time.perf_counter()
    f(x0).block_until_ready()
    fwd_s = time.perf_counter() - t

    out = dict(dtype=str(x0.dtype), horizon_s=T, steps=steps, loss=float(val),
               grad=dict(zip(KEYS, [float(v) for v in grad])),
               compile_s=round(compile_s, 2), forward_s=round(fwd_s, 4), grad_s=round(grad_s, 4))

    # finite differences (meaningful in float64)
    fd = []
    for i in range(len(KEYS)):
        h = 1e-5 * float(abs(x0[i]))
        e = jnp.zeros_like(x0).at[i].set(h)
        fd.append(float((f(x0 + e) - f(x0 - e)) / (2 * h)))
    out["finite_diff"] = dict(zip(KEYS, fd))

    # many designs at once: one vmapped gradient call
    k = jax.random.PRNGKey(1)
    xs = x0 * jax.random.uniform(k, (n_designs, 3), minval=0.85, maxval=1.15)
    vg = jax.jit(jax.vmap(jax.grad(loss)))
    vg(xs).block_until_ready()
    t = time.perf_counter()
    vg(xs).block_until_ready()
    out["batched_grad"] = dict(n_designs=n_designs, seconds=round(time.perf_counter() - t, 3))
    out["peak_mem_mb"] = _peak_mem_mb()
    return out


def mjx_grad_bench(T=1.0, dt=0.002):
    """Reverse-mode gradient through mjx.step: default model, then with constraints disabled.

    The default fails: MJX's constraint solver uses a while_loop, which reverse-mode autodiff
    can't handle. Disabling constraints (no floor contact) makes it differentiable.
    """
    return {"default": _mjx_grad(T, dt, disable_constraints=False),
            "constraints_disabled": _mjx_grad(T, dt, disable_constraints=True)}


def _mjx_grad(T, dt, disable_constraints):
    import mujoco
    from mujoco import mjx

    m = mujoco.MjModel.from_xml_string(build_mjcf(DroneDesign(), None, start_pos=START))
    m.opt.density = m.opt.viscosity = 0.0
    if disable_constraints:
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
    mx = mjx.put_model(m)
    quad = m.body("quad").id
    prm = params_from_design(design_dict(DroneDesign()))
    start = jnp.array(START)
    steps = int(round(T / dt))
    d0 = mjx.make_data(mx)
    d0 = d0.replace(qpos=d0.qpos.at[:3].set(start))

    def loss(ms):
        model = mx.replace(body_mass=mx.body_mass.at[quad].multiply(ms),
                           body_inertia=mx.body_inertia.at[quad].multiply(ms))

        def body(c, i):
            d, yaw, acc = c
            s = QuadState(p=d.qpos[:3], v=d.qvel[:3], q=d.qpos[3:7], w=d.qvel[3:6], f=d.act)
            u, yaw = controller(prm, s, reference(i * dt, start), yaw)
            d = mjx.step(model, d.replace(ctrl=u))
            return (d, yaw, acc + jnp.sum((d.qpos[:3] - reference((i + 1) * dt, start)[0])**2)), None

        (_, _, acc), _ = jax.lax.scan(body, (d0, jnp.zeros(()), jnp.zeros(())), jnp.arange(steps))
        return acc / steps

    out = dict(horizon_s=T, steps=steps)
    try:
        g = jax.jit(jax.grad(loss))
        t = time.perf_counter()
        v = g(jnp.array(1.0))
        v.block_until_ready()
        out["compile_s"] = round(time.perf_counter() - t, 2)
        t = time.perf_counter()
        v = g(jnp.array(1.0))
        v.block_until_ready()
        out["grad_s"] = round(time.perf_counter() - t, 4)
        out["grad"] = float(v)
        out["peak_mem_mb"] = _peak_mem_mb()
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out


def jax_grad_same_horizon(T=1.0, dt=0.002):
    """Pure-JAX gradient w.r.t. core mass over the same 1 s horizon, for a like-for-like time."""
    base = design_dict(DroneDesign())
    start = jnp.array(START)
    steps = int(round(T / dt))

    def loss(ms):
        d = dict(base)
        d["core_mass"] = base["core_mass"] * ms
        prm_dyn = params_from_design(d)
        prm_ctl = params_from_design(base)

        def body(c, i):
            s, yaw, acc = c
            u, yaw = controller(prm_ctl, s, reference(i * dt, start), yaw)
            s = step(prm_dyn, s, u, dt)
            return (s, yaw, acc + jnp.sum((s.p - reference((i + 1) * dt, start)[0])**2)), None

        (_, _, acc), _ = jax.lax.scan(body, (initial_state(START), jnp.zeros(()), jnp.zeros(())),
                                      jnp.arange(steps))
        return acc / steps

    g = jax.jit(jax.grad(loss))
    g(jnp.array(1.0)).block_until_ready()
    t = time.perf_counter()
    v = g(jnp.array(1.0))
    v.block_until_ready()
    return dict(horizon_s=T, grad_s=round(time.perf_counter() - t, 4), grad=float(v))


# =========================================================================== driver
def _sub(args):
    """Run one configuration in a fresh process so peak-memory numbers are per config."""
    cmd = [sys.executable, str(Path(__file__).resolve())] + args + ["--json"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    for line in r.stdout.splitlines()[::-1]:
        if line.startswith("{"):
            return json.loads(line)
    tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["no output"]
    return dict(error=tail[0][:200], args=" ".join(args))


def run_all(quick=False):
    t_all = time.perf_counter()
    print("fidelity ...", flush=True)
    fid = fidelity()
    print(json.dumps(fid["rows"], indent=1), flush=True)

    sweep = [("jax", "euler", 0.002, n) for n in ([1024, 16384] if quick else [1024, 4096, 16384, 65536, 262144])]
    sweep += [("jax", "rk4", 0.01, n) for n in ([16384] if quick else [4096, 65536])]
    sweep += [("mjx", "-", 0.002, n) for n in ([1024] if quick else [1024, 4096, 16384, 65536])]
    tp = []
    for backend, integ, dt, n in sweep:
        print(f"throughput {backend} {integ} dt={dt} n={n} ...", flush=True)
        r = _sub(["throughput", "--backend", backend, "--integrator", integ if integ != "-" else "euler",
                  "--dt", str(dt), "--n", str(n), "--steps", "1000"])
        r.setdefault("backend", backend)
        r.setdefault("n", n)
        print("  ", r, flush=True)
        tp.append(r)

    print("gradients ...", flush=True)
    g32 = _sub(["grad"])
    g64 = _sub(["grad", "--x64"])
    gm = _sub(["mjxgrad"])
    gj = _sub(["jaxgrad1s"])
    res = dict(fidelity=fid, throughput=tp, grad_f32=g32, grad_f64=g64, mjx_grad=gm, jax_grad_1s=gj,
               device=str(jax.devices()[0]), total_s=round(time.perf_counter() - t_all, 1))
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "jax_vs_mjx.json").write_text(json.dumps(res, indent=2))
    print(f"wrote {out / 'jax_vs_mjx.json'}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["all", "fidelity", "throughput", "grad", "mjxgrad", "jaxgrad1s"])
    ap.add_argument("--backend", default="jax", choices=["jax", "mjx"])
    ap.add_argument("--integrator", default="euler", choices=["euler", "rk4"])
    ap.add_argument("--dt", type=float, default=0.002)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--x64", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.mode == "all":
        run_all(a.quick)
        return
    try:
        r = {"fidelity": fidelity,
             "throughput": lambda: throughput(a.backend, a.n, a.steps, a.integrator, a.dt),
             "grad": grad_bench, "mjxgrad": mjx_grad_bench, "jaxgrad1s": jax_grad_same_horizon}[a.mode]()
    except Exception as e:  # noqa: BLE001  (OOM etc. reported, not raised)
        r = dict(error=f"{type(e).__name__}: {str(e).splitlines()[0][:200]}")
    print(json.dumps(r) if a.json else json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
