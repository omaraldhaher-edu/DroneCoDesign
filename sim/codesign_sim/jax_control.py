"""JAX port of controller.py + track.py's reference, so it runs inside jit/vmap/scan.

Same gains and logic as the NumPy versions; bench_jax_vs_mjx.py checks they agree.
Used as the shared "pilot" when comparing the pure-JAX dynamics against MJX.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax.numpy as jnp

from .jax_quad import G, QuadParams, QuadState, quat_to_R


class Gains(NamedTuple):
    kp: float = 6.0
    kd: float = 4.0
    k_att: float = 9.0
    k_rate: tuple = (28.0, 28.0, 12.0)


def _vee(m):
    return jnp.array([m[2, 1], m[0, 2], m[1, 0]])


def controller(params: QuadParams, s: QuadState, ref, last_yaw, gains: Gains = Gains()):
    """Returns (motor thrust commands (4,), new last_yaw)."""
    p_r, v_r, a_r = ref
    R = quat_to_R(s.q)
    a_cmd = a_r + gains.kp * (p_r - s.p) + gains.kd * (v_r - s.v) + jnp.array([0.0, 0.0, G])
    a_cmd = a_cmd.at[2].set(jnp.maximum(a_cmd[2], 0.3 * G))
    z_d = a_cmd / jnp.linalg.norm(a_cmd)

    yaw = jnp.where(jnp.linalg.norm(v_r[:2]) > 0.5, jnp.arctan2(v_r[1], v_r[0]), last_yaw)
    x_c = jnp.array([jnp.cos(yaw), jnp.sin(yaw), 0.0])
    y_d = jnp.cross(z_d, x_c)
    y_d = y_d / jnp.linalg.norm(y_d)
    R_d = jnp.stack([jnp.cross(y_d, z_d), y_d, z_d], axis=1)

    thrust = params.mass * jnp.dot(a_cmd, R[:, 2])
    e_R = 0.5 * _vee(R_d.T @ R - R.T @ R_d)
    rates = -gains.k_att * e_R
    return rate_controller(params, thrust, rates, s.w, gains), yaw


def rate_controller(params: QuadParams, thrust, rates_cmd, w, gains: Gains = Gains()):
    """(collective thrust, body rates): the RL action space -> 4 motor thrusts."""
    k = jnp.asarray(gains.k_rate)
    torque = params.J @ (k * (rates_cmd - w)) + jnp.cross(w, params.J @ w)
    f = params.unmix @ jnp.concatenate([thrust[None], torque])
    return jnp.clip(f, 0.0, params.fmax)


# ------------------------------------------------------------------ reference (track.py)
class Figure8(NamedTuple):
    ax: float = 9.0
    ay: float = 4.5
    h: float = 2.5
    dz: float = 0.8


def _p(c, phi):
    s, co = jnp.sin(phi), jnp.cos(phi)
    return jnp.array([c.ax * s, c.ay * 2 * s * co, c.h + c.dz * co])


def _dp(c, phi):
    return jnp.array([c.ax * jnp.cos(phi), c.ay * 2 * jnp.cos(2 * phi), -c.dz * jnp.sin(phi)])


def _ddp(c, phi):
    return jnp.array([-c.ax * jnp.sin(phi), -c.ay * 4 * jnp.sin(2 * phi), -c.dz * jnp.cos(phi)])


def _smoothstep(u):
    u = jnp.clip(u, 0.0, 1.0)
    return (10 * u**3 - 15 * u**4 + 6 * u**5,
            30 * u**2 - 60 * u**3 + 30 * u**4,
            60 * u - 180 * u**2 + 120 * u**3)


def reference(t, start, lap_time=9.0, t0=2.0, tr=3.0, path: Figure8 = Figure8()):
    """(pos, vel, acc) at time t: takeoff to the path start, then a speed-ramped figure-eight."""
    start = jnp.asarray(start)
    w = 2 * math.pi / lap_time
    s, ds, dds = _smoothstep(t / t0)
    delta = _p(path, 0.0) - start
    take = (start + s * delta, ds / t0 * delta, dds / t0**2 * delta)

    tau = t - t0
    ur = jnp.clip(tau / tr, 0.0, 1.0)
    s2, ds2, _ = _smoothstep(ur)
    ramp = tau < tr
    phi = jnp.where(ramp, w * tr * (2.5 * ur**4 - 3 * ur**5 + ur**6), w * (0.5 * tr + tau - tr))
    phid = jnp.where(ramp, w * s2, w)
    phidd = jnp.where(ramp, w * ds2 / tr, 0.0)
    d1 = _dp(path, phi)
    fly = (_p(path, phi), d1 * phid, _ddp(path, phi) * phid**2 + d1 * phidd)

    before = t < t0
    return tuple(jnp.where(before, a, b) for a, b in zip(take, fly))
