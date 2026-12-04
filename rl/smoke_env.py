"""Env sanity checks (CPU): autopilot lap through the action interface, random-action crash, throughput.

    JAX_PLATFORMS=cpu python -m rl.smoke_env
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from rl import env as E
from sim.codesign_sim import jax_control as jc
from sim.codesign_sim import jax_quad as jq


def autopilot_action(cell, s: E.EnvState, lap_time, yaw, gains=jc.Gains()):
    """Legacy position controller -> (thrust, rates) -> normalized action."""
    path = jc.Figure8(*cell.path)
    p_r, v_r, a_r = jc.reference(s.t, cell.start, lap_time, path=path)
    R = jq.quat_to_R(s.quad.q)
    a_cmd = a_r + gains.kp * (p_r - s.quad.p) + gains.kd * (v_r - s.quad.v) + jnp.array([0, 0, jq.G])
    a_cmd = a_cmd.at[2].set(jnp.maximum(a_cmd[2], 0.3 * jq.G))
    z_d = a_cmd / jnp.linalg.norm(a_cmd)
    yaw = jnp.where(jnp.linalg.norm(v_r[:2]) > 0.5, jnp.arctan2(v_r[1], v_r[0]), yaw)
    x_c = jnp.array([jnp.cos(yaw), jnp.sin(yaw), 0.0])
    y_d = jnp.cross(z_d, x_c); y_d = y_d / jnp.linalg.norm(y_d)
    R_d = jnp.stack([jnp.cross(y_d, z_d), y_d, z_d], axis=1)
    thrust = s.nominal.mass * jnp.dot(a_cmd, R[:, 2])
    rates = -gains.k_att * jc._vee(R_d.T @ R - R.T @ R_d) * 0.5
    a0 = thrust / (4 * s.nominal.fmax) * 2 - 1
    return jnp.concatenate([a0[None], rates / E.MAX_RATE]), yaw


def autopilot_lap(cell, cfg, design, lap_time=10.0, T=20.0):
    s = E.reset(cell, cfg, jax.random.PRNGKey(0), design, pert=E.NO_PERT, standard_start=True, train=False)

    def body(c, _):
        s, yaw, done = c
        a, yaw = autopilot_action(cell, s, lap_time, yaw)
        ns, r, d, info = E.step(cell, cfg._replace(episode_s=1e9, stall_s=1e9), s, a)
        ns = jax.tree_util.tree_map(lambda x, y: jnp.where(done, x, y), s, ns)
        return (ns, yaw, done | d), (info["passed"] & ~done, info["crash"] & ~done)

    (s, _, _), (passed, crash) = jax.lax.scan(body, (s, 0.0, False), None, length=int(T / E.CTRL_DT))
    return s, passed, crash


def main():
    cell, raw = E.load_cell()
    cfg = E.Config()
    for d in (6, 0):
        s, passed, crash = jax.jit(lambda: autopilot_lap(cell, cfg, d))()
        passed, crash = np.asarray(passed), np.asarray(crash)
        print(f"design rank {d+1}: autopilot (10 s reference) passes={int(s.passes)} "
              f"lap_time={float(s.lap_time):.3f}s crash={bool(crash.any())} "
              f"pass times={np.round(np.nonzero(passed)[0] * E.CTRL_DT, 2).tolist()}")

    # Random actions crash quickly; batched throughput.
    for n in (256, 2048):
        v_reset, v_step, v_obs = E.make_batched(cell, cfg, jnp.arange(20))
        keys = jax.random.split(jax.random.PRNGKey(1), n)
        s = jax.jit(v_reset)(keys)
        obs = v_obs(s)
        assert obs.shape == (n, E.OBS_DIM), obs.shape
        assert bool(jnp.all(jnp.isfinite(obs)))

        @jax.jit
        def roll(s, key):
            def body(c, k):
                s = c
                ka, ks = jax.random.split(k)
                a = jax.random.uniform(ka, (n, 4), minval=-1, maxval=1)
                s, o, r, d, info = v_step(jax.random.split(ks, n), s, a)
                return s, (r.mean(), d.mean(), info["crash"].mean(), info["passed"].sum())
            return jax.lax.scan(body, s, jax.random.split(key, 100))

        s2, out = roll(s, jax.random.PRNGKey(2)); jax.block_until_ready(s2)
        t0 = time.perf_counter(); s2, out = roll(s2, jax.random.PRNGKey(3)); jax.block_until_ready(s2)
        dt = time.perf_counter() - t0
        print(f"n={n}: {n*100/dt/1e6:.2f} M policy-steps/s on {jax.devices()[0].platform} "
              f"(x{E.SUBSTEPS} physics); random actions: done-rate/step {float(out[1].mean()):.3f}, "
              f"gate passes {int(out[3].sum())}")


if __name__ == "__main__":
    main()
