"""Side-by-side race video: the same drone flown by the teammates' tuned controller and by the RL policy.

Both flights run in the teammates' MuJoCo evaluator (create_sim / run_flight, real contacts, their lap
scoring) from the same standstill start. By default the replay is aligned at each drone's gate-0 crossing
(the lap start), so the video compares the scored lap; --align start replays from takeoff instead. Full states are recorded and then replayed together
in one scene: two identical airframes, white = tuned cascaded controller, blue = RL policy.

    python -m rl.render_race rl/runs/drone_rl_runs/ft_r7_s0 --rank 7 --out sim/videos/race_r7.mp4

Layout: overview camera on top (both drones), chase cameras below (left tuned, right RL), with timers.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rl import env as E
from rl.evaluate import load_ckpt
from rl.mujoco_verify import fly
from sim.render_demo import add_polyline

TUNED_RGB = np.array([0.93, 0.93, 0.90])   # white: baseline (gates are orange)
RL_RGB = np.array([0.16, 0.47, 0.84])      # blue
REC_EVERY = 5                               # record every 5 x 2 ms = 10 ms


def recorder(log):
    def hook(sim):
        base = sim.step
        state = {"k": 0}

        def step(n=1):
            for _ in range(n):
                base(1)
                state["k"] += 1
                if state["k"] % REC_EVERY == 0:
                    log.append((float(sim.t), sim.data.qpos.copy()))
        sim.step = step
        log.append((float(sim.t), sim.data.qpos.copy()))
        hook.sim = sim
    return hook


def fly_tuned(raw, design, extra_s):
    from task2drone.adapters.mujoco import create_sim, run_flight
    from task2drone.inner import FlightPlan
    from task2drone.models import EvaluationRequest
    info = raw["designs"][design]
    plan = FlightPlan.from_dict(info["tuned"]["plan"])
    req = EvaluationRequest.from_dict({"backend": "alan-mujoco-4.0.0-v3", "fidelity": "rigid-body-estimated-energy-v1",
                                       "inner_loop_settings": {}, "mission": info["mission"], "schema_version": "1.0",
                                       "seed": 0, "vehicle": info["vehicle"]})
    sim = create_sim(req, plan.reference_lap_time_s, plan=plan)
    log = []
    recorder(log)(sim)
    out = run_flight(req, plan.reference_lap_time_s, simulation=sim)
    sim.step(int(extra_s / sim.model.opt.timestep))
    return out, log, sim


def fly_rl(ck, cell, raw, design, extra_s):
    log = []
    hook = recorder(log)
    out = fly(ck, cell, raw, design, {"scenario_id": "nominal", "kind": "nominal"}, on_sim=hook)
    hook.sim.step(int(extra_s / hook.sim.model.opt.timestep))
    return out, log, hook.sim


def lap_window(out):
    starts = [t for t, g in out.gates_passed if g == 0]
    if not out.success or not starts:
        return None, None
    return starts[0], starts[0] + out.lap_time_s


def sample(log, t):
    ts = [x[0] for x in log]
    i = min(np.searchsorted(ts, t), len(log) - 1)
    return log[i][1]


def tint_dynamic(scn, start, rgb):
    for i in range(start, scn.ngeom):
        g = scn.geoms[i]
        if int(g.category) == int(mujoco.mjtCatBit.mjCAT_DYNAMIC):
            g.rgba[:3] = 0.3 * np.asarray(g.rgba[:3]) + 0.7 * rgb


def compose(renderer, model, d_main, d_other, rgb_main, rgb_other, cam, trails, opt, pert):
    renderer.update_scene(d_main, camera=cam, scene_option=opt)
    scn = renderer.scene
    tint_dynamic(scn, 0, rgb_main)
    n0 = scn.ngeom
    mujoco.mjv_addGeoms(model, d_other, opt, pert, int(mujoco.mjtCatBit.mjCAT_DYNAMIC), scn)
    tint_dynamic(scn, n0, rgb_other)
    for pts, rgba, w in trails:
        if len(pts) > 1:
            add_polyline(scn, pts, rgba, w)
    return renderer.render()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="RL run with ckpt_<ckpt>.pkl")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--rank", type=int, default=7)
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--tail-s", type=float, default=1.0, help="seconds shown after the slower lap finishes")
    ap.add_argument("--align", choices=["lap", "start"], default="lap")
    ap.add_argument("--preroll-s", type=float, default=0.7, help="seconds shown before the lap start (--align lap)")
    ap.add_argument("--out", default="sim/videos/race_r7.mp4")
    a = ap.parse_args()
    import imageio.v2 as imageio

    cell, raw = E.load_cell()
    design = a.rank - 1
    ck = load_ckpt(Path(a.run_dir) / f"ckpt_{a.ckpt}.pkl")
    out_t, log_t, sim_t = fly_tuned(raw, design, extra_s=a.tail_s + 0.1)
    out_r, log_r, _ = fly_rl(ck, cell, raw, design, extra_s=max(0.0, log_t[-1][0] - 2.0))
    lt, lr = lap_window(out_t), lap_window(out_r)
    print(f"tuned: success={out_t.success} lap={out_t.lap_time_s} window={lt}")
    print(f"RL:    success={out_r.success} lap={out_r.lap_time_s} window={lr}")
    if a.align == "lap":
        pre = min(a.preroll_s, lt[0], lr[0])
        off_t, off_r = lt[0] - pre, lr[0] - pre          # drone time = video time + offset
    else:
        pre, off_t, off_r = 0.0, 0.0, 0.0
    ends = [w[1] - o for w, o in ((lt, off_t), (lr, off_r)) if w[1] is not None]
    T = min(log_t[-1][0] - off_t, log_r[-1][0] - off_r, max(ends) + a.tail_s)

    model = sim_t.model
    dT, dR = mujoco.MjData(model), mujoco.MjData(model)
    W, H = 1280, 720
    big, small = mujoco.Renderer(model, H, W), mujoco.Renderer(model, H // 2, W // 2)
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    mujoco.mj_forward(model, dT)
    gates = np.array([dT.xpos[model.body(f"gate{i}").id] for i in range(E.N_GATES)])
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = gates.mean(0) + np.array([0, 0, -0.3])
    cam.distance = 1.05 * float(np.ptp(gates[:, :2], axis=0).max()) + 2.0
    cam.azimuth, cam.elevation = 90.0, -42.0
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
    font_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    rgba = lambda rgb, al=0.9: np.array([*rgb, al], np.float32)

    def timer(t, win):
        start, end = win
        if start is None:
            return "did not finish"
        if t < start:
            return "lap: approaching gate 0"
        if t < end:
            return f"lap: {t - start:5.2f} s"
        return f"FINISHED  {end - start:.2f} s"

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out, fps=a.fps, codec="libx264", quality=8, macro_block_size=8)
    trail_t, trail_r, snap = [], [], None
    try:
        for t in np.arange(0, T, 1.0 / a.fps):
            dT.qpos[:] = sample(log_t, t + off_t); dR.qpos[:] = sample(log_r, t + off_r)
            mujoco.mj_forward(model, dT); mujoco.mj_forward(model, dR)
            trail_t.append(dT.qpos[:3].copy()); trail_r.append(dR.qpos[:3].copy())
            n = int(1.5 * a.fps)
            trails = [(trail_t[-n:], rgba(TUNED_RGB), 0.03), (trail_r[-n:], rgba(RL_RGB), 0.03)]
            top = compose(big, model, dT, dR, TUNED_RGB, RL_RGB, cam, trails, opt, pert)
            left = compose(small, model, dT, dR, TUNED_RGB, RL_RGB, "chase", trails, opt, pert)
            right = compose(small, model, dR, dT, RL_RGB, TUNED_RGB, "chase", trails, opt, pert)
            img = Image.fromarray(np.vstack([top, np.hstack([left, right])]))
            dr = ImageDraw.Draw(img)
            c_t, c_r = tuple(int(255 * x) for x in TUNED_RGB), tuple(int(255 * x) for x in RL_RGB)
            dr.rectangle([0, 0, W, 44], fill=(20, 20, 20))
            dr.text((16, 8), (f"Same drone (design rank {a.rank}), same MuJoCo sim · lap clock  {max(0.0, t - pre):4.2f} s" if a.align == "lap" else f"Same drone (design rank {a.rank}), same MuJoCo sim · t = {t:4.2f} s"), font=font, fill=(240, 240, 240))
            for x0, col, name, win, off in ((0, c_t, "Tuned cascaded controller", lt, off_t), (W // 2, c_r, "RL policy (PPO)", lr, off_r)):
                dr.rectangle([x0, H, x0 + W // 2 - 1, H + 62], fill=(20, 20, 20))
                dr.rectangle([x0, H, x0 + 10, H + 62], fill=col)
                dr.text((x0 + 22, H + 4), name, font=font, fill=col)
                dr.text((x0 + 22, H + 36), timer(t + off, win), font=font_s, fill=(240, 240, 240))
            frame = np.asarray(img)
            writer.append_data(frame)
            if snap is None and lr[1] is not None and t + off_r >= lr[1]:
                snap = frame
    finally:
        writer.close(); big.close(); small.close()
    png = out.with_suffix(".png")
    imageio.imwrite(png, snap if snap is not None else frame)
    print("wrote", out, "and", png)


if __name__ == "__main__":
    main()
