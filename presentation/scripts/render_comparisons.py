"""Build matched, synchronized PowerPoint clips from archived MuJoCo evidence."""

from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import gzip
import json
import os
from pathlib import Path
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from task2drone.catalog import build_vehicle
from task2drone.cave import cave_catalog, cave_mission
from task2drone.cave_live import LiveBehavior, fly
from task2drone.cave_live_report import render
from task2drone.cave_live_study import CASES
from task2drone.delivery import DeliveryFlight, load_delivery_artifact
from task2drone.evaluation import Trial
from task2drone.models import CandidateDesign
from task2drone.replay import create_replay_sim, load_flight, save_winner

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
CAVE = RESULTS / "cave_live_v2"
OUT = ROOT / "presentation"
BUILD = ROOT / "build/comparison_presentation"
FPS = 24
WIDTH, HEIGHT = 1248, 432
BODY_SIZE = (608, 304)
COLORS = ("#86e0e2", "#f8c084")


def records(path):
    with gzip.open(path, "rt") as stream:
        yield from map(json.loads, stream)


def cave_trace(case, index, budget, behavior):
    row = next(row for c, i, row in records(CAVE / "trials.jsonl.gz") if (c, i) == (case, index))
    trials = json.loads(row["results"][0]["diagnostics"]["behavior_trials"])
    runs = next(trial["runs"] for trial in trials if trial["behavior"] == asdict(behavior))
    expected = next(run for run in runs if (run["layout_seed"], run["observation_seed"]) == (0, 0))
    spec = CASES[case]
    candidate = CandidateDesign.from_dict(row["candidate"])
    vehicle = build_vehicle(candidate, cave_mission(spec, budget_usd=budget), cave_catalog())
    outcome = fly(vehicle, spec, behavior, 0, record=True)
    for metric in ("success", "time_s", "energy_wh", "plans", "contact", "failure_code", "depth_m"):
        if expected[metric] != outcome[metric]:
            raise ValueError(f"{case}/{index} did not reproduce {metric}")
    trace = {"format": "cave-live-flight-v1", "spec": asdict(spec), "candidate": candidate.to_dict(),
             "observation_seed": 0, "behavior": asdict(behavior), "split": "training",
             "case": case, "budget_usd": budget, "outcome": outcome}
    with (OUT / "evidence" / f"{case}_{index}.json.gz").open("wb") as stream:
        stream.write(gzip.compress(json.dumps(trace, separators=(",", ":")).encode(), mtime=0))
    return trace


def font(size, bold=False):
    paths = (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    return next((ImageFont.truetype(path, size) for path in paths if Path(path).exists()),
                ImageFont.load_default(size=size))


FONTS = {size: font(size, size in (20, 25)) for size in (15, 17, 20, 25)}


def label(draw, xy, text, size, color="#e8f0fa"):
    draw.text(xy, text, fill=color, font=FONTS[size])


@contextmanager
def flight_camera(sim):
    import mujoco
    from sim.render_demo import add_polyline

    trail = []
    with mujoco.Renderer(sim.model, height=304, width=608) as renderer:
        with mujoco.Renderer(sim.model, height=108, width=192) as overview:
            def frame(color):
                trail.append(sim.data.qpos[:3].copy())
                renderer.update_scene(sim.data, camera="chase")
                rgba = np.array(Image.new("RGB", (1, 1), color)).ravel() / 255
                add_polyline(renderer.scene, trail[-90:], np.append(rgba, .85).astype(np.float32), .023)
                picture = Image.fromarray(renderer.render())
                overview.update_scene(sim.data, camera="overview")
                add_polyline(overview.scene, trail, np.append(rgba, .95).astype(np.float32), .06)
                picture.paste(Image.fromarray(overview.render()), (408, 7))
                ImageDraw.Draw(picture).rectangle((407, 6, 600, 115), outline="#d8e6f1")
                return picture
            yield frame


def compose(name, speed, titles, builds, summaries, stop_times, renderers, *, keyframe):
    path = OUT / "clips" / f"{name}.mp4"
    steps = int(np.ceil(max(stop_times) / speed * FPS))
    with imageio.get_writer(path, fps=FPS, codec="libx264", quality=8,
                            macro_block_size=8, pixelformat="yuv420p",
                            ffmpeg_params=["-movflags", "+faststart"]) as writer:
        last = [None, None]
        for step in range(steps + 1 + FPS):
            t = min(step, steps) * speed / FPS
            frame = Image.new("RGB", (WIDTH, HEIGHT), "#101b2b")
            draw = ImageDraw.Draw(frame)
            for i, render_frame in enumerate(renderers):
                x, color = 8 + 624 * i, COLORS[i]
                label(draw, (x + 10, 10), titles[i], 25, color)
                label(draw, (x + 10, 43), builds[i], 17)
                ended = t >= stop_times[i]
                if last[i] is None or not last[i][2]:
                    picture, message = render_frame(min(t, stop_times[i]), color)
                    last[i] = picture, message, ended
                picture, message, _ = last[i]
                frame.paste(picture, (x, 71))
                draw.rectangle((x, 71, x + 607, 374), outline="#44576f")
                label(draw, (x + 10, 382), summaries[i] if ended else message, 20, color)
                label(draw, (x + 10, 409), f"Simulation clock {min(t, stop_times[i]):05.1f} s   •   {speed:g}× playback", 15)
            writer.append_data(np.asarray(frame))
            if step == round(keyframe / speed * FPS):
                frame.save(BUILD / f"{name}.png")
    return path


def race():
    from task2drone.replay import validate_artifact

    winner = load_flight(RESULTS / "joint_tuning_v1/winners/payload_0.3_gap_0.5/best_flight.json")
    trials = records(RESULTS / "joint_tuning_v1/trials.jsonl.gz")
    fixed = next(row["trial"] for row in trials
                 if (row["payload_mass_kg"], row["gap_width_m"]) == (.3, .5)
                 and row["trial"]["candidate"] == {"battery_id": "tattu_1300_6s", "frame_id": "estimated_5in",
                                                   "propulsion_pair_id": "emax_2207_1900_dal5046"})
    base_path = save_winner(Trial.from_dict(fixed), BUILD)
    dest = OUT / "evidence/race_fixed.json"
    dest.write_bytes(base_path.read_bytes())
    baseline = load_flight(dest)
    validate_artifact(baseline)
    artifacts = (winner, baseline)
    with ExitStack() as stack:
        def render_race(flight):
            sim = create_replay_sim(flight)
            camera = stack.enter_context(flight_camera(sim))
            crossed = np.array([t for t, _ in flight.outcome.gates_passed])
            start = crossed[0]
            telemetry = np.asarray(flight.outcome.trajectory)

            def draw(t, color):
                while sim.t < start + t:
                    sim.step()
                position = np.array([np.interp(start + t, telemetry[:, 0], axis)
                                     for axis in telemetry[:, 1:4].T])
                if np.linalg.norm(position - sim.data.qpos[:3]) > .12:
                    raise ValueError("race video position differs from the archived flight")
                cleared = np.searchsorted(crossed[1:], start + t, side="right")
                return camera(color), f"{cleared}/6 gates cleared since start"
            return draw

        compose("gate_race", 1, ("Fastest tested race build", "Equally tuned fixed build"),
                ("1700 KV / HQ5543  ·  2200 mAh  ·  6-inch frame",
                 "1900 KV / DAL5046  ·  1300 mAh  ·  5-inch frame"),
                [f"Lap complete   {f.outcome.lap_time_s:.2f} s" for f in artifacts],
                [f.outcome.lap_time_s for f in artifacts],
                [render_race(f) for f in artifacts], keyframe=2)


def delivery():
    artifacts = [load_delivery_artifact(RESULTS / "delivery_v1" / f"{name}_0.5m.json.gz")
                 for name in ("winner", "fixed")]
    event_names = {"payload_attached": "Payload attached", "payload_detached": "Payload delivered"}

    with ExitStack() as stack:
        def render_delivery(flight):
            native = DeliveryFlight(flight.request)
            camera = stack.enter_context(flight_camera(native.sim))
            samples = flight.outcome.trajectory
            times = np.array([s.time_s for s in samples])
            poses = np.array([(*s.position_m, *s.attitude_wxyz) for s in samples])
            events = {e.name: e.time_s for e in flight.outcome.events}

            def draw(t, color):
                i = max(0, np.searchsorted(times, t, side="right") - 1)
                qpos = native.sim.data.qpos
                qpos[:] = [np.interp(t, times, component) for component in poses.T]
                qpos[3:] /= np.linalg.norm(qpos[3:])
                attached = events["payload_attached"] <= t < events["payload_detached"]
                native.sim.model.geom_rgba[native.payload, 3] = float(attached)
                native.mj.mj_forward(native.sim.model, native.sim.data)
                phase = {"pickup": "Approaching pickup", "ingress": "Carrying payload",
                         "carry": "Carrying payload", "return": "Returning empty",
                         "complete": "Landed at home"}[samples[i].phase]
                for name, message in event_names.items():
                    if events[name] <= t < events[name] + 1.4:
                        phase = message
                return camera(color), f"{phase}   ·   {samples[i].energy_wh:.2f} Wh"
            return draw

        compose("payload_delivery", 2.5, ("Fastest tested delivery build", "Equally tuned fixed build"),
                ("1900 KV / DAL5046  ·  2200 mAh  ·  6-inch frame",
                 "1900 KV / DAL5046  ·  1300 mAh  ·  5-inch frame"),
                [f"Home   {f.outcome.time_s:.2f} s   ·   {f.outcome.energy_wh:.2f} Wh" for f in artifacts],
                [f.outcome.time_s for f in artifacts],
                [render_delivery(f) for f in artifacts], keyframe=9)


def cave(case, name, indexes, budget, speed, titles, builds, keyframe):
    behavior = LiveBehavior(1.55, 2.9, 7.0)
    traces = [cave_trace(case, index, budget, behavior) for index in indexes]
    with ExitStack() as stack:
        def cave_camera(trace, index):
            path = BUILD / f"{case}_{index}.mp4"
            render(trace, path, fps=FPS / speed)
            reader = stack.enter_context(imageio.get_reader(path))
            frames = iter(reader)
            last = None
            depth = np.asarray(trace["outcome"]["trajectory"])
            start_z = depth[0, 3]
            confirmed = next((e["time_s"] for e in trace["outcome"]["events"]
                              if e["phase"] == "confirmed_target"), float("inf"))

            def draw(t, _color):
                nonlocal last
                last = next(frames, last)
                source = Image.fromarray(last)
                view = Image.new("RGB", BODY_SIZE, "#0b1421")
                region = source.crop((14, 79, 622, 463))
                region.thumbnail((432, 278), Image.Resampling.LANCZOS)
                view.paste(region, (0, 23))
                range_view = source.crop((638, 145, 1009, 422))
                range_view.thumbnail((169, 248), Image.Resampling.LANCZOS)
                view.paste(range_view, (436, 78))
                pen = ImageDraw.Draw(view)
                label(pen, (8, 2), "Body camera", 15)
                label(pen, (438, 53), "Range returns", 15)
                label(pen, (441, 214), "Elevation colors", 15)
                current_depth = max(0, start_z - np.interp(t, depth[:, 0], depth[:, 3]))
                phase = "Target confirmed · returning" if t >= confirmed else "Exploring"
                message = f"{phase}   ·   depth {current_depth:.2f} m" if case == "shaft_dark" else phase
                return view, message
            return draw

        summaries = []
        for trace in traces:
            outcome = trace["outcome"]
            summary = f"Returned   {outcome['time_s']:.2f} s"
            if case == "shaft_dark" and outcome["success"]:
                summary += f"   ·   {outcome['depth_m']:.2f} m max depth"
            if not outcome["success"]:
                summary = "Timed out   ·   target unconfirmed"
            summaries.append(summary)
        compose(name, speed, titles, builds, summaries, [x["outcome"]["time_s"] for x in traces],
                [cave_camera(trace, i) for i, trace in zip(indexes, traces)], keyframe=keyframe)


def main():
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    for directory in (BUILD, OUT / "evidence", OUT / "clips"):
        directory.mkdir(parents=True, exist_ok=True)
    work = {
        "race": race,
        "delivery": delivery,
        "shaft": lambda: cave("shaft_dark", "dark_shaft", (109, 113), 1250, 7,
                              ("Best feasible shaft build", "2D ranging alternative"),
                              ("Depth camera + thermal  ·  $932.95",
                               "2D lidar + thermal  ·  $612.95"), 20),
        "branch": lambda: cave("branch_dark", "dark_branch", (5, 29), 800, 4,
                               ("Best fit under $800", "Larger-frame alternative"),
                               ("5-inch frame  ·  2D lidar + thermal",
                                "7-inch frame  ·  2D lidar + thermal"), 15),
    }
    for name in sys.argv[1:] or work:
        work[name]()
        print(f"Verified and rendered {name}", flush=True)


if __name__ == "__main__":
    main()
