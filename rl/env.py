"""Batched JAX gate-racing environment for the reliability cell (pure functions, vmap-able).

Plant: sim/codesign_sim/jax_quad.py with per-vehicle drag fitted to MuJoCo (rl/export_cell.py).
Action: (collective thrust, body rates) -> the existing rate controller + mixer
(jax_control.rate_controller), run with the dynamics at 2 ms substeps under a 100 Hz
policy; this is exactly what MuJoCo QuadSim does with `external_action`.

Scoring follows the teammates' GateRaceTracker: a gate counts when the centre crosses its
plane forwards inside the opening shrunk by the airframe radius (both axes); crossing a
different gate inside its opening fails with GATE_ORDER; a lap is gates 0..5 then 0, timed
from the first gate-0 crossing. Collisions (gate bars, posts, ground) are geometric checks
with a sphere of that same airframe radius, consistent with the aperture rule.

Each env samples a design (from an allowed set) and, optionally, a physical perturbation
from the teammates' i.i.d. bounds at every reset. The controller/observation always uses
the *nominal* design, like their apply_scenario: the plant changes, the pilot's model does not.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from sim.codesign_sim import jax_control as jc
from sim.codesign_sim import jax_quad as jq

CELL_PATH = Path(__file__).resolve().parent / "data" / "cell_0.3kg_0.50m.json"

CTRL_DT = 0.01        # policy period [s]
SUBSTEPS = 5          # physics/rate-controller steps per policy step (2 ms, as MuJoCo)
MAX_RATE = jnp.array([10.0, 10.0, 4.0])   # rad/s at |action| = 1
POST_RADIUS = 0.03
N_GATES = 6
LAP_PASSES = N_GATES + 1


class Config(NamedTuple):
    episode_s: float = 12.0          # training episode cap (eval uses its own horizon)
    randomize: bool = True           # physical perturbations at reset
    random_start_frac: float = 0.7   # fraction of resets started mid-track (exploration)
    progress_w: float = 1.0
    gate_bonus: float = 5.0
    crash_penalty: float = 10.0
    time_penalty: float = 0.01       # per policy step (1/s): hovering in front of a gate is not free
    wide_gate_frac: float = 0.5      # training episodes whose narrow gate is widened at random...
    wide_gate_max: float = 1.5       # ...up to this opening [m] (the policy observes the opening)
    hard_gate_start_frac: float = 0.4  # share of mid-track starts placed just before the narrow gate
    stall_s: float = 3.0             # training: end the episode (crash penalty) if no gate passed for this long
    axis_w: float = 1.0              # weight of distance-from-gate-axis in the progress potential
    axis_range: float = 3.0          # [m] in front of the gate over which the axis term fades in
    rate_w: float = 0.005
    smooth_w: float = 0.01
    oriented_gates: bool = False     # gate fit/collisions from the frame footprint rotated by the attitude
                                     # (False = bounding sphere of radius clearance, the teammates' rule)


# ----------------------------------------------------------------------------- cell data
class Cell(NamedTuple):
    """Static arrays; designs are stacked along axis 0."""
    gate_pos: jax.Array      # (6,3)
    gate_n: jax.Array        # (6,3) forward normal
    gate_lat: jax.Array      # (6,3) lateral axis
    gate_inner: jax.Array    # (6,)
    gate_bar: jax.Array      # (6,)
    gate_phi: jax.Array      # (6,) path phase of each gate
    start: jax.Array         # (3,)
    path: tuple              # (ax, ay, h, dz)
    mass: jax.Array          # (D,)
    inertia: jax.Array       # (D,3)
    arm: jax.Array           # (D,)
    fmax: jax.Array          # (D,)
    km: jax.Array            # (D,)
    tau: jax.Array           # (D,)
    drag: jax.Array          # (D,3)
    clearance: jax.Array     # (D,)
    features: jax.Array      # (D,F) normalized design descriptor for the policy
    iid_lo: jax.Array        # (6,) mass, thrust, lag, drag, wind_x, wind_y
    iid_hi: jax.Array
    angle: jax.Array = None  # (D,) arm angle [rad] (pi/4 = symmetric X)
    prop_r: jax.Array = None  # (D,) propeller radius [m]


CORE_HALF = (0.07, 0.035, 0.025)   # core box half extents [m] (drone_model.DroneDesign.core_size)
PROP_Z = 0.03                      # prop plane height above the frame [m]


def design_features(mass, inertia, fmax, arm, clr, drag, angle_deg=None, half_width=None, half_length=None):
    """Normalized design descriptor seen by the policy (8 entries; 12 in the arm-angle space)."""
    tw = 4 * fmax / (mass * 9.81)
    f = [mass / 1.0, tw / 6.0, inertia[:, 0] * 300, inertia[:, 2] * 200, arm / 0.12, clr / 0.2,
         drag[:, 0] * 100, drag[:, 2] * 60]
    if angle_deg is not None:
        f += [inertia[:, 1] * 300, angle_deg / 45.0, half_width / 0.2, half_length / 0.2]
    return np.stack(f, 1)


def obs_dim(cell: "Cell") -> int:
    return OBS_DIM - 8 + int(cell.features.shape[1])


def load_cell(path: Path = CELL_PATH) -> tuple[Cell, dict]:
    raw = json.loads(Path(path).read_text())
    tr = raw["track"]
    g = tr["gates"]
    yaw = np.array([x["yaw"] for x in g])
    ds = raw["designs"]
    mass = np.array([d["mass_kg"] for d in ds])
    inertia = np.array([d["inertia_diag"] for d in ds])
    fmax = np.array([d["max_thrust_per_motor_n"] for d in ds])
    arm = np.array([d["arm_length_m"] for d in ds])
    drag = np.array([d["fluid"]["drag_quad"] for d in ds])
    clr = np.array([d["clearance_m"] for d in ds])
    prop_r = np.array([d["prop_radius_m"] for d in ds])
    angled = any("arm_angle_deg" in d for d in ds)
    angle_deg = np.array([d.get("arm_angle_deg", 45.0) for d in ds])
    features = design_features(mass, inertia, fmax, arm, clr, drag, *(
        (angle_deg, np.array([d["half_width_m"] for d in ds]), np.array([d["half_length_m"] for d in ds]))
        if angled else ()))
    b = raw["iid_bounds"]
    keys = ("mass_scale", "thrust_scale", "motor_lag_scale", "drag_scale", "wind_x_m_s", "wind_y_m_s")
    cell = Cell(
        gate_pos=jnp.array([x["pos"] for x in g]),
        gate_n=jnp.array(np.stack([np.cos(yaw), np.sin(yaw), 0 * yaw], 1)),
        gate_lat=jnp.array(np.stack([-np.sin(yaw), np.cos(yaw), 0 * yaw], 1)),
        gate_inner=jnp.array([x["inner"] for x in g]),
        gate_bar=jnp.array([x["bar"] for x in g]),
        gate_phi=jnp.array([(k + 0.5) * 2 * math.pi / N_GATES for k in range(N_GATES)]),
        start=jnp.array(tr["start"]),
        path=(tr["ax"], tr["ay"], tr["h"], tr["dz"]),
        mass=jnp.array(mass), inertia=jnp.array(inertia), arm=jnp.array(arm), fmax=jnp.array(fmax),
        km=jnp.array([d["torque_coeff_m"] for d in ds]), tau=jnp.array([d["motor_time_const_s"] for d in ds]),
        drag=jnp.array(drag), clearance=jnp.array(clr), features=jnp.array(features, dtype=jnp.float32),
        iid_lo=jnp.array([b[k][0] for k in keys]), iid_hi=jnp.array([b[k][1] for k in keys]),
        angle=jnp.array(np.radians(angle_deg)), prop_r=jnp.array(prop_r),
    )
    return cell, raw


def nominal_params(cell: Cell, d):
    return jq.params_from_physical(cell.mass[d], cell.inertia[d], cell.arm[d], cell.fmax[d],
                                   cell.km[d], cell.tau[d], drag_body=cell.drag[d], arm_angle=cell.angle[d])


def plant_params(cell: Cell, d, pert):
    """pert = (mass, thrust, lag, drag, wind_x, wind_y) scales, as in task2drone.validation."""
    return jq.params_from_physical(cell.mass[d] * pert[0], cell.inertia[d] * pert[0], cell.arm[d],
                                   cell.fmax[d], cell.km[d], cell.tau[d] * pert[2],
                                   drag_body=cell.drag[d] * pert[3],
                                   wind=jnp.array([pert[4], pert[5], 0.0]), thrust_eff=pert[1],
                                   arm_angle=cell.angle[d])


NO_PERT = jnp.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])


# ----------------------------------------------------------------------------- state
class EnvState(NamedTuple):
    quad: jq.QuadState
    t: jax.Array
    steps: jax.Array
    target: jax.Array          # index of the next gate to pass
    passes: jax.Array          # ordered gate passes so far
    first_pass_t: jax.Array    # time of the first gate-0 pass (lap start), -1 if none
    lap_time: jax.Array        # -1 until the lap completes
    prev_dist: jax.Array
    prev_action: jax.Array
    design: jax.Array
    pert: jax.Array            # (6,)
    gate_inner: jax.Array      # (6,) openings this episode (training may widen the narrow gate)
    last_pass_t: jax.Array     # time of the latest gate pass (or of the reset), for stall detection
    nominal: jq.QuadParams
    plant: jq.QuadParams


def _path_point(cell, phi):
    ax, ay, h, dz = cell.path
    c = jc.Figure8(ax, ay, h, dz)
    return jc._p(c, phi), jc._dp(c, phi)


def _yaw_quat(yaw):
    return jnp.array([jnp.cos(yaw / 2), 0.0, 0.0, jnp.sin(yaw / 2)])


def reset(cell: Cell, cfg: Config, key, design, pert=None, standard_start=None, train=True):
    """design: int index. pert: (6,) or None to sample (if cfg.randomize). standard_start: bool or None=random.
    train=False gives the exact evaluation task (true gate openings)."""
    k_pert, k_start, k_phi, k_pos, k_spd, k_yaw, k_wide, k_wu, k_hard, k_hu = jax.random.split(key, 10)
    if pert is None:
        u = jax.random.uniform(k_pert, (6,))
        sampled = cell.iid_lo + u * (cell.iid_hi - cell.iid_lo)
        pert = jnp.where(cfg.randomize, sampled, NO_PERT)
    if standard_start is None:
        standard_start = jax.random.uniform(k_start) >= cfg.random_start_frac
    # Opening randomization (training only): widen the narrowest gate in some episodes.
    narrow = jnp.argmin(cell.gate_inner)
    widened = cell.gate_inner[narrow] + jax.random.uniform(k_wu) * (cfg.wide_gate_max - cell.gate_inner[narrow])
    use_wide = train & (jax.random.uniform(k_wide) < cfg.wide_gate_frac)
    gate_inner = cell.gate_inner.at[narrow].set(jnp.where(use_wide, widened, cell.gate_inner[narrow]))
    # Mid-track start: random phase (or just before the narrow gate), near the path, moving along it.
    seg = 2 * math.pi / N_GATES
    phi_uniform = jax.random.uniform(k_phi, (), minval=0.0, maxval=2 * math.pi)
    phi_hard = jnp.mod(cell.gate_phi[narrow] - seg * jax.random.uniform(k_hu, (), minval=0.15, maxval=0.85),
                       2 * math.pi)
    phi = jnp.where(jax.random.uniform(k_hard) < cfg.hard_gate_start_frac, phi_hard, phi_uniform)
    p_path, tangent = _path_point(cell, phi)
    t_hat = tangent / jnp.linalg.norm(tangent)
    p_mid = p_path + 0.3 * jax.random.normal(k_pos, (3,))
    v_mid = t_hat * jax.random.uniform(k_spd, (), minval=0.0, maxval=6.0)
    yaw_mid = jnp.arctan2(t_hat[1], t_hat[0]) + 0.3 * jax.random.normal(k_yaw)
    target_mid = jnp.mod(jnp.ceil(phi / seg - 0.5), N_GATES).astype(jnp.int32)

    p = jnp.where(standard_start, cell.start, p_mid)
    v = jnp.where(standard_start, jnp.zeros(3), v_mid)
    # Standard start = MuJoCo QuadSim's initial state: identity attitude, motors at rest.
    q = jnp.where(standard_start, jnp.array([1.0, 0.0, 0.0, 0.0]), _yaw_quat(yaw_mid))
    target = jnp.where(standard_start, 0, target_mid)
    nominal = nominal_params(cell, design)
    plant = plant_params(cell, design, pert)
    hover = nominal.mass * jq.G / 4
    quad = jq.QuadState(p=p, v=v, q=q, w=jnp.zeros(3), f=jnp.where(standard_start, 0.0, hover) * jnp.ones(4))
    dist = _potential(cell, cfg, target, p)
    return EnvState(quad=quad, t=jnp.zeros(()), steps=jnp.zeros((), jnp.int32), target=target,
                    passes=jnp.zeros((), jnp.int32), first_pass_t=-jnp.ones(()), lap_time=-jnp.ones(()),
                    prev_dist=dist, prev_action=jnp.zeros(4), design=jnp.asarray(design, jnp.int32),
                    pert=pert, gate_inner=gate_inner, last_pass_t=jnp.zeros(()), nominal=nominal, plant=plant)


# ----------------------------------------------------------------------------- observation
OBS_DIM = 9 + 3 + 3 + 1 + 2 * 7 + 4 + 8


def observe(cell: Cell, s: EnvState):
    R = jq.quat_to_R(s.quad.q)
    p, v, w = s.quad.p, s.quad.v, s.quad.w
    clr = cell.clearance[s.design]
    parts = [R.reshape(-1), (R.T @ v) / 10.0, w / 10.0, p[2:3] / 3.0]
    for k in range(2):
        g = jnp.mod(s.target + k, N_GATES)
        rel = R.T @ (cell.gate_pos[g] - p)
        parts += [rel / 5.0, R.T @ cell.gate_n[g], ((s.gate_inner[g] / 2 - clr) * 10.0)[None]]
    parts += [s.prev_action, cell.features[s.design]]
    return jnp.concatenate(parts).astype(jnp.float32)


# ----------------------------------------------------------------------------- dynamics
def _action_to_command(nominal: jq.QuadParams, a):
    a = jnp.clip(a, -1.0, 1.0)
    thrust = (a[0] + 1.0) * 0.5 * 4.0 * nominal.fmax
    rates = a[1:] * MAX_RATE
    return thrust, rates


def footprint_extents(R, arm, angle, prop_r, axes):
    """Half extent of the airframe along each world axis in `axes` (K,3), for attitude R (body->world):
    four prop discs (radius prop_r, in the body xy plane at the motor positions) and the core box."""
    c, s = jnp.cos(angle), jnp.sin(angle)
    m = jnp.stack([jnp.stack([c, -s]), jnp.stack([-c, s]), jnp.stack([c, s]), jnp.stack([-c, -s])]) * arm
    m = jnp.concatenate([m, jnp.full((4, 1), PROP_Z)], 1) @ R.T            # (4,3) motor hubs in world
    bz = R[:, 2]
    disc = prop_r * jnp.sqrt(jnp.clip(1.0 - (axes @ bz) ** 2, 0.0, 1.0))  # (K,) projected disc radius
    props = jnp.max(jnp.abs(m @ axes.T), 0) + disc
    core = jnp.abs(axes @ R) @ jnp.array(CORE_HALF)
    return jnp.maximum(props, core)


def _gate_events(cell: Cell, clr, p0, p1, target, inner, ext=None):
    """Ordered-gate crossing (GateRaceTracker rule) and geometric collisions for segment p0->p1.
    clr: bounding-sphere radius. ext: optional (lateral, vertical, normal) per-gate half extents of the
    oriented airframe, replacing the sphere for the aperture and frame-ring checks."""
    c_lat, c_vert, c_n = (clr, clr, clr) if ext is None else ext
    rel0 = p0 - cell.gate_pos
    rel1 = p1 - cell.gate_pos
    a = jnp.sum(rel0 * cell.gate_n, 1)
    b = jnp.sum(rel1 * cell.gate_n, 1)
    crosses = (a < 0) & (b >= 0)
    frac = jnp.clip(-a / jnp.where(crosses, b - a, 1.0), 0.0, 1.0)
    off = rel0 + frac[:, None] * (rel1 - rel0)
    lat = jnp.abs(jnp.sum(off * cell.gate_lat, 1))
    vert = jnp.abs(off[:, 2])
    half_lat, half_vert = inner / 2 - c_lat, inner / 2 - c_vert
    inside = (lat <= half_lat) & (vert <= half_vert)
    passing = crosses & inside
    idx = jnp.arange(N_GATES)
    target_pass = passing[target]
    wrong = jnp.any(passing & (idx != target))
    # Frame ring (bars) as a square annulus expanded by the airframe radius.
    out_lat, out_vert = inner / 2 + cell.gate_bar + c_lat, inner / 2 + cell.gate_bar + c_vert
    hit_plane = crosses & ~inside & (lat < out_lat) & (vert < out_vert)
    x1 = jnp.abs(b)
    y1 = jnp.abs(jnp.sum(rel1 * cell.gate_lat, 1))
    z1 = jnp.abs(rel1[:, 2])
    in_slab = x1 < cell.gate_bar / 2 + c_n
    hit_ring = in_slab & ~((y1 <= half_lat) & (z1 <= half_vert)) & (y1 < out_lat) & (z1 < out_vert)
    post_top = cell.gate_pos[:, 2] - inner / 2 - cell.gate_bar
    hit_post = (jnp.sqrt(b**2 + y1**2) < POST_RADIUS + clr) & (p1[2] < post_top + clr)
    collide = jnp.any(hit_plane | hit_ring | hit_post)
    return target_pass, frac[target], wrong, collide


def _potential(cell: Cell, cfg: Config, g, p):
    rel = p - cell.gate_pos[g]
    x = rel @ cell.gate_n[g]
    perp = jnp.sqrt((rel @ cell.gate_lat[g]) ** 2 + rel[2] ** 2 + 1e-12)
    w = jnp.where(x < 0, jnp.clip(1.0 + x / cfg.axis_range, 0.0, 1.0), 0.0)
    return jnp.linalg.norm(rel) + cfg.axis_w * perp * w


def step(cell: Cell, cfg: Config, s: EnvState, action):
    """One 100 Hz policy step. Returns (state, reward, done, info) without auto-reset."""
    thrust, rates = _action_to_command(s.nominal, action)

    def sub(q, _):
        u = jc.rate_controller(s.nominal, thrust, rates, q.w)
        return jq.step_euler(s.plant, q, u, CTRL_DT / SUBSTEPS), None

    quad, _ = jax.lax.scan(sub, s.quad, None, length=SUBSTEPS)
    p0, p1 = s.quad.p, quad.p
    t1 = s.t + CTRL_DT
    clr = cell.clearance[s.design]
    ext = None
    if cfg.oriented_gates:
        R = jq.quat_to_R(quad.q)
        d = s.design
        ext_of = lambda axes: footprint_extents(R, cell.arm[d], cell.angle[d], cell.prop_r[d], axes)
        ext = (ext_of(cell.gate_lat), ext_of(jnp.tile(jnp.array([0.0, 0.0, 1.0]), (N_GATES, 1))), ext_of(cell.gate_n))
        clr = cell.arm[d] + cell.prop_r[d]          # posts: horizontal bounding circle
    passed, frac, wrong, collide = _gate_events(cell, clr, p0, p1, s.target, s.gate_inner, ext)

    t_cross = s.t + frac * CTRL_DT
    passes = s.passes + passed.astype(jnp.int32)
    first_pass_t = jnp.where(passed & (s.first_pass_t < 0) & (s.target == 0), t_cross, s.first_pass_t)
    # Ordered passes guarantee gates 1..5 in between, so the next gate-0 pass after the lap
    # start closes the lap (also correct for mid-track training starts).
    lap_done = passed & (s.target == 0) & (s.first_pass_t >= 0)
    lap_time = jnp.where(lap_done & (s.lap_time < 0), t_cross - s.first_pass_t, s.lap_time)
    new_target = jnp.where(passed, jnp.mod(s.target + 1, N_GATES), s.target)

    ground = (p1[2] < 0.03) & (s.t > 0.3)
    oob = (jnp.abs(p1[0]) > 10.0) | (jnp.abs(p1[1]) > 8.0) | (p1[2] > 7.0)
    bad = ~jnp.all(jnp.isfinite(p1))
    crash = collide | ground | oob | wrong | bad

    # Potential-based progress: distance to the target gate's centre plus, while approaching,
    # distance from the gate axis (pulls the approach onto the axis before the narrow opening).
    d_old = _potential(cell, cfg, s.target, p1)
    progress = s.prev_dist - d_old
    new_dist = _potential(cell, cfg, new_target, p1)
    last_pass_t = jnp.where(passed, t1, s.last_pass_t)
    stall = (t1 - last_pass_t > cfg.stall_s) & ~crash
    a = jnp.clip(action, -1.0, 1.0)
    reward = (cfg.progress_w * progress + cfg.gate_bonus * passed - cfg.crash_penalty * (crash | stall)
              - cfg.time_penalty
              - cfg.rate_w * jnp.linalg.norm(quad.w) - cfg.smooth_w * jnp.sum((a - s.prev_action) ** 2))
    reward = jnp.where(bad, -cfg.crash_penalty, reward)

    steps = s.steps + 1
    timeout = t1 >= cfg.episode_s
    done = crash | stall | timeout
    quad = jax.tree_util.tree_map(lambda x, y: jnp.where(bad, x, y), s.quad, quad)  # never carry NaNs
    ns = s._replace(quad=quad, t=t1, steps=steps, target=new_target, passes=passes, first_pass_t=first_pass_t,
                    lap_time=lap_time, prev_dist=new_dist, prev_action=a, last_pass_t=last_pass_t)
    info = {"passed": passed, "crash": crash, "collide": collide, "wrong": wrong, "ground": ground,
            "lap_time": lap_time, "lap_done": lap_done, "passes": passes, "stall": stall,
            "timeout": timeout & ~crash & ~stall}
    return ns, reward.astype(jnp.float32), done, info


# ----------------------------------------------------------------------------- batched helpers
def make_batched(cell: Cell, cfg: Config, designs):
    """designs: 1-D int array of allowed design indices (sampled uniformly at each reset)."""
    designs = jnp.asarray(designs, jnp.int32)

    def _reset(key):
        kd, kr = jax.random.split(key)
        d = designs[jax.random.randint(kd, (), 0, designs.shape[0])]
        return reset(cell, cfg, kr, d)

    def _step(key, s, a):
        ns, r, done, info = step(cell, cfg, s, a)
        rs = _reset(key)
        ns = jax.tree_util.tree_map(lambda x, y: jnp.where(done, x, y), rs, ns)
        return ns, observe(cell, ns), r, done, info

    v_reset = jax.vmap(_reset)
    v_step = jax.vmap(_step)
    v_obs = jax.vmap(lambda s: observe(cell, s))
    return v_reset, v_step, v_obs
