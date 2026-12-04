"""Film synchronized body-camera replays of a native cave evolution study."""

import gzip
import json
import xml.etree.ElementTree as ET
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from render_comparisons import font

from task2drone.adapters.mujoco import ensure_runtime
from task2drone.cave_live import LiveSpec, generate_cave, native_xml
from task2drone.models import ResolvedVehicle

SIZE = (1248, 704)
FPS = 24
ACCELERATION = 21.25
PALETTE = {
    "depth_thermal": "#72dce7",
    "lidar_3d_thermal": "#c3b6ff",
    "lidar_2d_thermal": "#ffbf82",
}
SENSORS = {
    "depth_thermal": "Depth",
    "lidar_3d_thermal": "3D lidar",
    "lidar_2d_thermal": "2D lidar",
}
TYPE = {
    (n, bold): font(n, bold)
    for n in (17, 19, 21, 23, 26, 30, 34)
    for bold in (False, True)
}


def text(draw, pos, value, size, color="#e9f0fc", bold=False):
    draw.text(pos, value, font=TYPE[size, bold], fill=color)


@contextmanager
def body_view(spec, record, *, width=300, height=174, show_marker=True):
    """Render the native scene at each archived pose, using a display lamp."""
    mj = ensure_runtime()
    vehicle = ResolvedVehicle.from_dict(record["vehicle"])
    world = generate_cave(spec)
    scene = ET.fromstring(native_xml(vehicle, world))
    body = scene.find("./worldbody/body[@name='quad']")
    ET.SubElement(
        body,
        "light",
        name="view_lamp",
        pos=".10 0 .06",
        dir="1 0 -.07",
        directional="false",
        castshadow="false",
        cutoff="58",
        diffuse=".82 .88 .98",
    )
    model = mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
    data = mj.MjData(model)
    option = mj.MjvOption()
    option.geomgroup[3] = 1
    option.geomgroup[5] = int(show_marker)
    poses = np.array(record["replay"]["trajectory"])
    with mj.Renderer(model, height=height, width=width) as renderer:

        def render(t, marker_visible=show_marker):
            option.geomgroup[5] = int(marker_visible)
            data.qpos[:] = [np.interp(t, poses[:, 0], vals) for vals in poses[:, 1:8].T]
            data.qpos[3:] /= np.linalg.norm(data.qpos[3:])
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera="cave_fpv", scene_option=option)
            return Image.fromarray(renderer.render())

        yield render


def elevation_background(world):
    """Audience-side cutaway of the shared layout."""
    panel = Image.new("RGB", (172, 174), "#142234")
    draw = ImageDraw.Draw(panel)
    scale = 10
    xmin, ymax = 0.65, 7.65
    offset_x, offset_y = 7, 40

    def point(x, z):
        return offset_x + scale * (x - xmin), offset_y + scale * (ymax - z)

    resolution = world.spec.resolution_m
    for x, z in np.argwhere(np.any(~world.solid, axis=1)):
        left, bottom = point(x * resolution, z * resolution)
        if 0 <= left <= 167:
            draw.rectangle(
                (left, bottom - resolution * scale, left + resolution * scale, bottom),
                fill="#344b62",
            )
    sx, sz = point(world.start[0], world.start[2])
    mx, mz = point(world.target[0], world.target[2])
    draw.ellipse((sx - 3, sz - 3, sx + 3, sz + 3), fill="#edf3fc")
    draw.ellipse((mx - 4, mz - 4, mx + 4, mz + 4), fill="#f0a264")
    text(draw, (9, 8), "SIDE VIEW", 17, "#b8cade", True)
    text(draw, (9, 132), "Entry       Marker", 17, "#b8cade")
    return panel, point


def outcome_label(record, clock):
    replay = record["replay"]
    if clock < replay["time_s"]:
        confirmed = any(
            event["phase"] == "confirmed_target" and event["time_s"] <= clock
            for event in replay["events"]
        )
        return "Marker found • returning" if confirmed else "Exploring"
    if replay["success"]:
        return f"Returned in {replay['time_s']:.1f} s"
    return {
        "TARGET_NOT_CONFIRMED": "Timed out before finding marker",
        "COLLISION": "Collision",
        "NO_REACHABLE_FRONTIER": "Exploration stalled",
        "RETURN_TIMEOUT": "Timed out on return",
        "RETURN_BLOCKED": "Return blocked",
        "RETURN_POSE_MISS": "Missed the return zone",
    }.get(replay["failure_code"], replay["failure_code"].replace("_", " ").capitalize())


def tile(
    frame, x, y, item, parent_id, clock, renderer, profile, positions, scored, leader
):
    draw = ImageDraw.Draw(frame)
    genome = item["genome"]
    color = PALETTE[genome["bundle"]]
    arm = genome["arm_m"] * 1000
    fill = "#1c2d41" if not scored or not leader else "#233f49"
    draw.rounded_rectangle(
        (x, y, x + 481, y + 267),
        radius=9,
        fill=fill,
        outline="#72dce7" if leader and scored else "#364b65",
        width=2,
    )
    text(
        draw,
        (x + 13, y + 10),
        f"#{item['id']:02d}   {SENSORS[genome['bundle']]}   /   {arm:.1f} mm",
        26,
        color,
        True,
    )
    if parent_id:
        ancestry = "KEPT" if parent_id == item["id"] else f"FROM #{parent_id:02d}"
        text(draw, (x + 372, y + 16), ancestry, 17, "#bfd0e4", True)

    frame.paste(renderer, (x + 4, y + 48))
    background, point = profile
    map_frame = background.copy()
    map_draw = ImageDraw.Draw(map_frame)
    limit = int(np.searchsorted(positions[:, 0], clock, side="right"))
    trail = [point(q[1], q[3]) for q in positions[:limit:2]]
    if len(trail) > 1:
        map_draw.line(trail, fill=color, width=3)
    px, py = point(
        *[np.interp(clock, positions[:, 0], positions[:, i]) for i in (1, 3)]
    )
    map_draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=color)
    frame.paste(map_frame, (x + 305, y + 48))
    message = outcome_label(item, clock)
    if scored:
        completions = item["training_successes"]
        duration = f"   /   {item['mean_time_s']:.1f} s mean" if completions else ""
        message = f"{completions}/2 layouts completed{duration}"
    text(draw, (x + 13, y + 233), message, 21, color, True)


def rail(draw, generations, records, g, score_now, final):
    x = 1013
    text(draw, (x, 101), "SELECTION", 23, "#95dded", True)
    text(draw, (x, 140), "Return first,", 21)
    text(draw, (x, 168), "then mean time", 21)
    draw.line((x, 211, 1219, 211), fill="#3d536f", width=1)
    text(draw, (x, 231), "BEST TIME", 21, "#95dded", True)
    for i, gen in enumerate(generations):
        y = 277 + i * 43
        text(draw, (x, y), f"G{gen['index']}", 21, "#a3b8d2", True)
        if i < g or (i == g and score_now):
            champion = records[gen["elite_id"]]
            result = (
                f"{champion['mean_time_s']:.2f} s"
                if champion["training_successes"]
                else "no return"
            )
            text(draw, (x + 56, y), result, 21, "#f1f6fd", i == g)
    if not score_now:
        return
    elite = records[generations[g]["elite_id"]]
    runner = generations[g]["runner_up_id"]
    if final:
        text(draw, (x, 534), "FINAL LEADER", 19, "#95dded", True)
        text(
            draw,
            (x, 571),
            f"{elite['genome']['arm_m'] * 1000:.1f} mm",
            30,
            "#f1f6fd",
            True,
        )
        text(draw, (x, 617), SENSORS[elite["genome"]["bundle"]] + " + thermal", 19)
    else:
        text(draw, (x, 534), "PARENTS", 19, "#95dded", True)
        text(
            draw, (x, 571), f"#{elite['id']:02d}  +  #{runner:02d}", 30, "#f1f6fd", True
        )
        text(draw, (x, 617), "Mutate arm & sensor", 19)


def render_study(folder):
    summary = json.loads((folder / "summary.json").read_text())
    with gzip.open(folder / "candidates.json.gz", "rt", encoding="utf-8") as stream:
        records = {row["id"]: row for row in json.load(stream)}
    spec = LiveSpec(**summary["spec"])
    world = generate_cave(spec)
    profile = elevation_background(world)
    generations = summary["generations"]
    output = folder.parent / "Cave Evolution.mp4"
    with imageio.get_writer(
        output,
        fps=FPS,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=8,
        ffmpeg_params=["-movflags", "+faststart"],
    ) as writer:
        for g, gen in enumerate(generations):
            items = [records[i] for i in gen["candidate_ids"]]
            positions = [np.asarray(record["replay"]["trajectory"]) for record in items]
            last_times = [item["replay"]["time_s"] for item in items]
            steps = int(np.ceil(max(last_times) / ACCELERATION * FPS))
            score_frames = FPS if g < len(generations) - 1 else FPS * 2
            with ExitStack() as stack:
                renderers = [
                    stack.enter_context(body_view(spec, item)) for item in items
                ]
                cached = [None] * len(items)
                for step in range(steps + score_frames):
                    clock = min(step / FPS * ACCELERATION, max(last_times))
                    scored = step >= steps
                    frame = Image.new("RGB", SIZE, "#0d1928")
                    draw = ImageDraw.Draw(frame)
                    text(
                        draw,
                        (22, 13),
                        f"Generation {gen['index']} / {len(generations)}",
                        34,
                        bold=True,
                    )
                    if scored:
                        pass_count = sum(
                            row["training_successes"] == len(summary["training_seeds"])
                            for row in items
                        )
                        status = (
                            f"{pass_count}/4 designs completed both training layouts"
                        )
                    else:
                        status = f"Matched run clock  {clock:04.1f} s"
                    text(draw, (414, 25), status, 23, "#a7c5df", True)
                    for i, item in enumerate(items):
                        t = min(last_times[i], clock)
                        if cached[i] is None or cached[i][0] != t:
                            cached[i] = (t, renderers[i](t))
                        tile(
                            frame,
                            18 + (i % 2) * 490,
                            77 + (i // 2) * 276,
                            item,
                            gen["parent_ids"][i],
                            t,
                            cached[i][1],
                            profile,
                            positions[i],
                            scored,
                            item["id"] == gen["elite_id"],
                        )
                    rail(
                        draw, generations, records, g, scored, g == len(generations) - 1
                    )
                    text(
                        draw,
                        (22, 670),
                        f"Same cave and seed in four independent flights   /   {ACCELERATION:g}× playback   /   Display lamp",
                        19,
                        "#b4c7dc",
                    )
                    writer.append_data(np.asarray(frame))
                    if g == 0 and step == 23:
                        frame.save(folder.parent / "poster.png")
            print(f"Rendered generation {gen['index']}", flush=True)
    return output


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(render_study(args.folder))
