"""Real-time excerpts from matched sensor trials, with ground-truth marker hidden."""

import gzip
import json
from contextlib import ExitStack
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from render_cave_evolution import body_view
from render_comparisons import font

from task2drone.cave_live import LiveSpec, generate_cave

OUT = Path("runs/cave_sensor_comparison")
FPS = 24
SIZE = (1280, 720)
NAMES = {
    "lidar_2d": "2D lidar + RGB",
    "lidar_2d_thermal": "2D lidar + thermal",
    "depth_thermal": "Depth camera + thermal",
    "lidar_3d_thermal": "3D lidar + thermal",
}
FONTS = {
    (n, b): font(n, b)
    for n in (18, 20, 22, 24, 26, 29, 33, 38, 43)
    for b in (False, True)
}
WHITE, MUTED, CYAN, GOLD = "#f4f8ff", "#c4d2df", "#87e1db", "#ffca91"


def label(pen, x, y, msg, size=22, color=WHITE, bold=False):
    pen.text((x, y), msg, font=FONTS[size, bold], fill=color)


def load(case, bundle):
    with gzip.open(OUT / f"{case}_{bundle}.json.gz", "rt") as f:
        return json.load(f)


def map_panel(world, axis):
    mask = np.any(~world.solid, axis=1 if axis == 2 else 2)
    panel = Image.new("RGB", (602, 151), "#172638")
    pen = ImageDraw.Draw(panel)

    def point(x, v):
        return (25 + 35 * (x - 0.4), 15 + 16 * ((8.5 if axis == 2 else 8.9) - v))

    r = world.resolution
    for x, v in np.argwhere(mask):
        left, bottom = point(x * r, v * r)
        pen.rectangle((left, bottom - 16 * r, left + 35 * r, bottom), fill="#344d63")
    return panel, point


def status(row, t):
    r = row["replay"]
    confirmed = next(
        (e["time_s"] for e in r["events"] if e["phase"] == "confirmed_target"),
        float("inf"),
    )
    if t >= r["time_s"] - 1e-6:
        return (
            "Home after confirmation"
            if r["success"]
            else "Timeout • zero confirmations"
        )
    if t >= confirmed:
        return f"Confirmed at {confirmed:.1f} s • returning"
    if any(s <= t for s in r["bearings"]):
        return "Bearing received • approaching"
    return "Exploring • no target bearing"


def chapter(writer, case, bundles, windows, poster=False):
    rows = [load(case, b) for b in bundles]
    spec = LiveSpec(**rows[0]["spec"])
    world = generate_cave(spec)
    axis = 1 if case == "branch_dark" else 2
    projection, point = map_panel(world, axis)
    states = [np.array(row["replay"]["trajectory"]) for row in rows]
    with ExitStack() as stack:
        cameras = [
            stack.enter_context(
                body_view(spec, row, width=602, height=230, show_marker=False)
            )
            for row in rows
        ]
        for start, end, caption in windows:
            for step in range(round((end - start) * FPS)):
                t = start + step / FPS
                frame = Image.new("RGB", SIZE, "#0e1928")
                d = ImageDraw.Draw(frame)
                title = "Flat branch" if axis == 1 else "Vertical shaft"
                label(d, 25, 15, title, 38, WHITE, True)
                label(d, 26, 69, caption, 24)
                label(d, 944, 25, f"Flight clock   {t:04.1f} s", 24, CYAN, True)
                for i, (row, series, cam) in enumerate(zip(rows, states, cameras)):
                    x = 24 + i * 633
                    color = (GOLD, CYAN)[i]
                    u = min(t, row["replay"]["time_s"])
                    label(d, x, 120, NAMES[row["bundle"]], 29, color, True)
                    label(d, x + 459, 127, f"${row['cost']:,.0f} build", 18, MUTED)
                    recent_bearing = any(
                        u - 0.45 < s <= u for s in row["replay"]["bearings"]
                    )
                    frame.paste(cam(u, marker_visible=recent_bearing), (x, 171))
                    sub = projection.copy()
                    draw = ImageDraw.Draw(sub)
                    prev = series[series[:, 0] <= u]
                    path = [point(p[1], p[axis + 1]) for p in prev[::2]]
                    here = point(
                        np.interp(u, series[:, 0], series[:, 1]),
                        np.interp(u, series[:, 0], series[:, axis + 1]),
                    )
                    if path:
                        draw.line(path + [here], fill=color, width=4)
                    home = point(world.start[0], world.start[axis])
                    for pos, r, fill in ((home, 8, None), (here, 5, color)):
                        draw.ellipse(
                            (pos[0] - r, pos[1] - r, pos[0] + r, pos[1] + r),
                            fill=fill,
                            outline=WHITE,
                            width=2,
                        )
                    label(
                        draw,
                        8,
                        4,
                        "OVERHEAD" if axis == 1 else "SIDE VIEW",
                        18,
                        MUTED,
                        True,
                    )
                    frame.paste(sub, (x, 413))
                    label(d, x, 581, status(row, u), 26, color, True)
                    depth = max(
                        0, world.start[2] - np.min(series[series[:, 0] <= u, 3])
                    )
                    desc = (
                        f"Deepest descent   {depth:.2f} m"
                        if axis == 2
                        else "White ring = entry"
                    )
                    label(d, x, 621, desc, 20, MUTED)
                label(
                    d,
                    24,
                    677,
                    "1× playback   /   display-lit cameras   /   amber marker enabled only after a recent onboard bearing",
                    20,
                    MUTED,
                )
                writer.append_data(np.asarray(frame))
                if poster and start == 15 and step == FPS * 5:
                    frame.save(OUT / "poster.png")


def scorecard(writer):
    frame = Image.new("RGB", SIZE, "#0e1928")
    d = ImageDraw.Draw(frame)
    label(d, 45, 37, "Which sensor package got home?", 43, WHITE, True)
    label(
        d,
        46,
        109,
        "Matched 126 mm airframe, mission lighting 0.01 lux, same layout and noise seed per course",
        22,
        MUTED,
    )
    for x, msg in [
        (48, "SENSOR PACKAGE"),
        (525, "BUILD COST"),
        (741, "FLAT BRANCH"),
        (1013, "SHAFT"),
    ]:
        label(d, x, 195, msg, 20, CYAN, True)
    for i, b in enumerate(NAMES):
        branch, shaft = [load(case, b) for case in ("branch_dark", "shaft_dark")]
        y = 254 + i * 74
        d.line((45, y - 18, 1225, y - 18), fill="#32465d")
        label(d, 48, y, NAMES[b], 26, WHITE, True)
        label(d, 525, y, f"${branch['cost']:,.0f}", 26)
        for x, row in [(741, branch), (1013, shaft)]:
            r = row["replay"]
            label(
                d,
                x,
                y,
                f"{r['time_s']:.1f} s home" if r["success"] else "85 s timeout",
                24,
                CYAN if r["success"] else GOLD,
            )
    label(
        d,
        48,
        588,
        "The RGB detector switches off below 1 lux in this model.",
        24,
        WHITE,
    )
    label(
        d,
        48,
        633,
        "The planar planner stays near entry altitude. Both 3D ranging options supported descent.",
        22,
        MUTED,
    )
    for _ in range(7 * FPS):
        writer.append_data(np.asarray(frame))


if __name__ == "__main__":
    with imageio.get_writer(
        OUT / "Cave Sensor Comparison.mp4",
        fps=FPS,
        codec="libx264",
        quality=8,
        macro_block_size=8,
        pixelformat="yuv420p",
        ffmpeg_params=["-movflags", "+faststart"],
    ) as writer:
        chapter(
            writer,
            "branch_dark",
            ("lidar_2d", "lidar_2d_thermal"),
            [
                (
                    8,
                    17,
                    "Same planar scanner. Thermal can recognize the marker in the dark.",
                ),
                (
                    23,
                    29,
                    "Later in the same flights: watch the thermal build return to the entry.",
                ),
            ],
        )
        chapter(
            writer,
            "shaft_dark",
            ("lidar_2d_thermal", "lidar_3d_thermal"),
            [
                (8, 15, "Both carry thermal. The marker is now down a shaft."),
                (
                    15,
                    24,
                    "The 3D scan supports descent. Thermal confirms the marker below.",
                ),
                (
                    32,
                    38,
                    "Later in the same flights: the 3D lidar build reaches the entry.",
                ),
            ],
            poster=True,
        )
        scorecard(writer)
