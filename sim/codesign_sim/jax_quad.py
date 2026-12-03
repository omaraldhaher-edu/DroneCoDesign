"""Pure-JAX quadrotor dynamics: a lean, differentiable alternative to MJX for RL training.

The quad is one rigid body driven by four motor thrusts with first-order lag. There is no
general physics engine: no collision pipeline, constraint solver or kinematic tree. That
is why it's fast, and why everything here is explicit and easy to extend (battery,
thrust curves, body-frame drag).

Conventions match the MuJoCo model in drone_model.py:
  motor order FR, BL, FL, BR; spin = [+1, +1, -1, -1]; quaternion = (w, x, y, z);
  p, v in world frame; w (angular velocity) in body frame; f = actual motor thrusts [N].

Everything is a pure function of (params, state, action), so it works under jit / vmap /
grad. Vmapping over QuadParams gives every environment its own design.
"""
from __future__ import annotations

import math
from dataclasses import asdict
from typing import NamedTuple

import jax
import jax.numpy as jnp

G = 9.81
SPIN = jnp.array([1.0, 1.0, -1.0, -1.0])
MOTOR_DIRS = jnp.array([[1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [-1.0, -1.0]]) / math.sqrt(2.0)
MOTOR_Z = 0.012          # motor height above the frame plane (drone_model.py)
_EPS = 1e-12             # keeps sqrt differentiable at 0


class QuadParams(NamedTuple):
    mass: jax.Array        # ()     kg
    J: jax.Array           # (3,3)  kg m^2, body frame
    J_inv: jax.Array       # (3,3)
    motor_xy: jax.Array    # (4,2)  m
    km: jax.Array          # ()     yaw torque / thrust [m]
    fmax: jax.Array        # ()     N per motor
    tau_m: jax.Array       # ()     s, motor time constant
    unmix: jax.Array       # (4,4)  [T, tau_x, tau_y, tau_z] -> motor thrusts
    drag_lin: jax.Array    # (3,)   N / (m/s)
    drag_quad: jax.Array   # (3,)   N / (m/s)^2
    # Optional terms. The defaults switch them off, so older code paths are unchanged.
    drag_body: jax.Array = 0.0   # (3,) N/(m/s)^2 per body axis: F_i = -c_i |v_i| v_i on airspeed
    wind: jax.Array = 0.0        # (3,) m/s, world frame
    thrust_eff: jax.Array = 1.0  # () scales the motor wrench (thrust and yaw torque)


class QuadState(NamedTuple):
    p: jax.Array   # (3,)
    v: jax.Array   # (3,)
    q: jax.Array   # (4,) w, x, y, z
    w: jax.Array   # (3,) body rates
    f: jax.Array   # (4,) motor thrusts


# --------------------------------------------------------------------------- params
def design_dict(design) -> dict:
    """DroneDesign dataclass -> plain dict (values can then be swapped for jnp tracers)."""
    d = asdict(design)
    d["core_size"] = tuple(d["core_size"])
    return d


def _mixer(motor_xy, km):
    mix = jnp.stack([jnp.ones(4), motor_xy[:, 1], -motor_xy[:, 0], -SPIN * km])
    return jnp.linalg.inv(mix)


def params_from_design(d: dict, drag_lin=0.0, drag_quad=0.0) -> QuadParams:
    """Analytic mass/inertia from the design (differentiable w.r.t. every entry of d).

    Core = solid box, arms = thin rods from the centre, motors = point masses.
    Same geometry as drone_model.build_mjcf; small differences vs MuJoCo's exact
    geom inertia are reported by bench_jax_vs_mjx.py.
    """
    L = d["arm_length"]
    mc, mm, ma = d["core_mass"], d["motor_mass"], d["arm_mass"]
    hx, hy, hz = d["core_size"]
    eye = jnp.eye(3)

    I_core = (mc / 3.0) * jnp.diag(jnp.array([hy**2 + hz**2, hx**2 + hz**2, hx**2 + hy**2]))
    u = jnp.concatenate([MOTOR_DIRS, jnp.zeros((4, 1))], axis=1)                 # (4,3)
    I_arms = (ma * L**2 / 3.0) * (4 * eye - jnp.einsum("ki,kj->ij", u, u))
    r = jnp.concatenate([MOTOR_DIRS * L, jnp.full((4, 1), MOTOR_Z)], axis=1)     # (4,3)
    I_mot = mm * (jnp.sum(r**2) * eye - jnp.einsum("ki,kj->ij", r, r))
    J = I_core + I_arms + I_mot

    motor_xy = MOTOR_DIRS * L
    km = jnp.asarray(d["torque_coeff"])
    return QuadParams(
        mass=jnp.asarray(mc + 4 * (mm + ma)),
        J=J, J_inv=jnp.linalg.inv(J),
        motor_xy=motor_xy, km=km,
        fmax=jnp.asarray(d["max_thrust"]),
        tau_m=jnp.asarray(d["motor_time_const"]),
        unmix=_mixer(motor_xy, km),
        drag_lin=jnp.broadcast_to(jnp.asarray(drag_lin, dtype=J.dtype), (3,)),
        drag_quad=jnp.broadcast_to(jnp.asarray(drag_quad, dtype=J.dtype), (3,)),
    )


def motor_dirs(arm_angle):
    """Unit motor directions (FR, BL, FL, BR) for arms at +-arm_angle [rad] from the body x axis.
    arm_angle = pi/4 is the symmetric X (MOTOR_DIRS); smaller = long and narrow, larger = wide and short."""
    c, s = jnp.cos(arm_angle), jnp.sin(arm_angle)
    return jnp.stack([jnp.stack([c, -s]), jnp.stack([-c, s]), jnp.stack([c, s]), jnp.stack([-c, -s])])


def params_from_physical(mass, inertia_diag, arm_length, fmax, km, tau_m,
                         drag_body=(0.0, 0.0, 0.0), wind=(0.0, 0.0, 0.0), thrust_eff=1.0,
                         arm_angle=None) -> QuadParams:
    """Params from aggregate mass and diagonal inertia, as the teammates' catalog vehicles define them.

    Every argument may be a traced jnp value (for vmap over designs or randomization).
    arm_angle: None = symmetric X; else the stretched-X arm angle [rad] (see motor_dirs).
    """
    inertia_diag = jnp.asarray(inertia_diag)
    J = jnp.diag(inertia_diag)
    dirs = MOTOR_DIRS if arm_angle is None else motor_dirs(arm_angle)
    motor_xy = dirs * arm_length
    km = jnp.asarray(km)
    return QuadParams(
        mass=jnp.asarray(mass), J=J, J_inv=jnp.diag(1.0 / inertia_diag),
        motor_xy=motor_xy, km=km, fmax=jnp.asarray(fmax), tau_m=jnp.asarray(tau_m),
        unmix=_mixer(motor_xy, km),
        drag_lin=jnp.zeros(3), drag_quad=jnp.zeros(3),
        drag_body=jnp.asarray(drag_body), wind=jnp.asarray(wind), thrust_eff=jnp.asarray(thrust_eff),
    )


def params_from_mujoco(model, drag_lin=0.0, drag_quad=0.0) -> QuadParams:
    """Read mass/inertia/actuators from a compiled MuJoCo model (for validation)."""
    import mujoco
    import numpy as np

    bid = model.body("quad").id
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, model.body_iquat[bid])
    R = R.reshape(3, 3)
    J = jnp.asarray(R @ np.diag(model.body_inertia[bid]) @ R.T)
    motor_xy = jnp.asarray(model.site_pos[:4, :2])
    km = jnp.asarray(abs(model.actuator_gear[0, 5]))
    return QuadParams(
        mass=jnp.asarray(model.body_subtreemass[bid]),
        J=J, J_inv=jnp.linalg.inv(J), motor_xy=motor_xy, km=km,
        fmax=jnp.asarray(model.actuator_ctrlrange[0, 1]),
        tau_m=jnp.asarray(model.actuator_dynprm[0, 0]),
        unmix=_mixer(motor_xy, km),
        drag_lin=jnp.full((3,), drag_lin), drag_quad=jnp.full((3,), drag_quad),
    )


def initial_state(p0) -> QuadState:
    p0 = jnp.asarray(p0, dtype=jnp.result_type(float))
    z3 = jnp.zeros(3, p0.dtype)
    return QuadState(p=p0, v=z3, q=jnp.array([1.0, 0, 0, 0], p0.dtype), w=z3, f=jnp.zeros(4, p0.dtype))


# --------------------------------------------------------------------------- math
def quat_to_R(q):
    w, x, y, z = q
    return jnp.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def quat_mul(a, b):
    w = a[0] * b[0] - jnp.dot(a[1:], b[1:])
    v = a[0] * b[1:] + b[0] * a[1:] + jnp.cross(a[1:], b[1:])
    return jnp.concatenate([w[None], v])


def quat_integrate(q, w_body, dt):
    """q <- q * exp(w dt / 2), exact for constant body rate over dt."""
    half = 0.5 * w_body * dt
    n = jnp.sqrt(jnp.sum(half**2) + _EPS)
    dq = jnp.concatenate([jnp.cos(n)[None], half * (jnp.sin(n) / n)])
    q = quat_mul(q, dq)
    return q / jnp.linalg.norm(q)


# --------------------------------------------------------------------------- dynamics
def _accels(params: QuadParams, s: QuadState):
    R = quat_to_R(s.q)
    f = params.thrust_eff * s.f
    thrust = jnp.sum(f)
    xy = params.motor_xy
    torque = jnp.array([
        jnp.sum(xy[:, 1] * f),
        -jnp.sum(xy[:, 0] * f),
        -jnp.sum(SPIN * params.km * f),
    ])
    speed = jnp.sqrt(jnp.sum(s.v**2) + _EPS)
    drag = params.drag_lin * s.v + params.drag_quad * speed * s.v
    # Body-axis quadratic drag on airspeed. This matches MuJoCo's inertia-box fluid model,
    # fitted per vehicle in rl/export_cell.py; MuJoCo's linear and rotational terms are
    # about 1000x smaller and are left out.
    v_air_b = R.T @ (s.v - params.wind)
    drag = drag + R @ (params.drag_body * jnp.sqrt(v_air_b**2 + _EPS) * v_air_b)
    acc = R[:, 2] * thrust / params.mass + jnp.array([0.0, 0.0, -G]) - drag / params.mass
    w_dot = params.J_inv @ (torque - jnp.cross(s.w, params.J @ s.w))
    return acc, w_dot


def step_euler(params: QuadParams, s: QuadState, u, dt) -> QuadState:
    """Semi-implicit Euler: the same scheme MuJoCo's implicitfast uses for this system."""
    u = jnp.clip(u, 0.0, params.fmax)
    acc, w_dot = _accels(params, s)
    v = s.v + acc * dt
    w = s.w + w_dot * dt
    return QuadState(
        p=s.p + v * dt, v=v,
        q=quat_integrate(s.q, w, dt), w=w,
        f=s.f + dt * (u - s.f) / params.tau_m,
    )


def _deriv(params, s: QuadState, u):
    acc, w_dot = _accels(params, s)
    q_dot = 0.5 * quat_mul(s.q, jnp.concatenate([jnp.zeros(1, s.w.dtype), s.w]))
    return QuadState(p=s.v, v=acc, q=q_dot, w=w_dot, f=(u - s.f) / params.tau_m)


def step_rk4(params: QuadParams, s: QuadState, u, dt) -> QuadState:
    """Classic RK4 (action held constant over dt). Allows a larger dt for the same accuracy."""
    u = jnp.clip(u, 0.0, params.fmax)
    add = lambda a, b, h: jax.tree_util.tree_map(lambda x, y: x + h * y, a, b)
    k1 = _deriv(params, s, u)
    k2 = _deriv(params, add(s, k1, dt / 2), u)
    k3 = _deriv(params, add(s, k2, dt / 2), u)
    k4 = _deriv(params, add(s, k3, dt), u)
    out = jax.tree_util.tree_map(lambda x, a, b, c, d: x + dt / 6 * (a + 2 * b + 2 * c + d), s, k1, k2, k3, k4)
    return out._replace(q=out.q / jnp.linalg.norm(out.q))


def step(params, s, u, dt, integrator: str = "euler") -> QuadState:
    return (step_rk4 if integrator == "rk4" else step_euler)(params, s, u, dt)


def crashed(s: QuadState):
    """Ground contact as a geometric check (no contact physics needed for racing)."""
    return s.p[2] < 0.0
