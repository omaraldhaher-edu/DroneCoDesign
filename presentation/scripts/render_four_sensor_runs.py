"""Synchronized flight footage for the two mission-specific sensor slides."""

from contextlib import ExitStack

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from render_sensor_story import (
    CYAN,
    FPS,
    GOLD,
    MUTED,
    NAMES,
    OUT,
    SIZE,
    WHITE,
    body_view,
    label,
    load,
    map_panel,
    status,
)

from task2drone.cave_live import LiveSpec, generate_cave


def film(case, title, end, poster_time):
    rows = [load(case, bundle) for bundle in NAMES]
    spec = LiveSpec(**rows[0]["spec"])
    world = generate_cave(spec)
    axis = 1 if case == "branch_dark" else 2
    background, point = map_panel(world, axis)
    background = background.resize((270, 137), Image.Resampling.LANCZOS)
    traces = [np.array(row["replay"]["trajectory"]) for row in rows]

    def projected(x, v):
        px, py = point(x, v)
        return px * 270 / 602, py * 137 / 151

    clocks = [
        *np.arange(8, end, 1 / FPS),
        *np.arange(82, 85, 1 / FPS),
        *([85.0] * (4 * FPS)),
    ]
    with ExitStack() as stack:
        movie = stack.enter_context(
            imageio.get_writer(
                OUT / f"{title}.mp4",
                fps=FPS,
                codec="libx264",
                quality=8,
                pixelformat="yuv420p",
                macro_block_size=8,
                ffmpeg_params=["-movflags", "+faststart"],
            )
        )
        cameras = [
            stack.enter_context(
                body_view(spec, row, width=320, height=158, show_marker=False)
            )
            for row in rows
        ]
        cached = [None] * 4
        for index, t in enumerate(clocks):
            frame = Image.new("RGB", SIZE, "#0e1928")
            d = ImageDraw.Draw(frame)
            label(d, 21, 10, title, 38, WHITE, True)
            label(
                d,
                21,
                61,
                "0.01 lux   /   same 126 mm airframe and controller   /   real-time excerpts",
                20,
                MUTED,
            )
            clock_label = "Deadline excerpt" if t >= 82 else "Flight clock"
            label(d, 915, 23, f"{clock_label}   {t:.1f} s", 24, CYAN, True)
            for i, (row, trace, cam) in enumerate(zip(rows, traces, cameras)):
                x, y = 17 + (i % 2) * 635, 103 + (i // 2) * 276
                color = (GOLD, "#95dfa9", "#8ed7eb", "#c2b3ff")[i]
                d.rounded_rectangle((x, y, x + 612, y + 263), radius=8, fill="#1a2b3d")
                label(d, x + 12, y + 6, NAMES[row["bundle"]], 26, color, True)
                label(d, x + 460, y + 12, f"${row['cost']:,.0f} build", 18, MUTED)
                outcome = row["replay"]
                u = min(t, outcome["time_s"])
                if cached[i] is None or cached[i][0] != u:
                    seen = any(u - 0.45 < s <= u for s in outcome["bearings"])
                    cached[i] = (u, cam(u, marker_visible=seen))
                frame.paste(cached[i][1], (x + 9, y + 53))
                sub = background.copy()
                m = ImageDraw.Draw(sub)
                past = trace[trace[:, 0] <= u]
                trail = [projected(p[1], p[axis + 1]) for p in past[::2]]
                here = projected(
                    np.interp(u, trace[:, 0], trace[:, 1]),
                    np.interp(u, trace[:, 0], trace[:, axis + 1]),
                )
                if trail:
                    m.line(trail + [here], fill=color, width=3)
                hx, hy = projected(world.start[0], world.start[axis])
                m.ellipse((hx - 5, hy - 5, hx + 5, hy + 5), outline=WHITE, width=2)
                px, py = here
                m.ellipse((px - 4, py - 4, px + 4, py + 4), fill=color)
                label(
                    m, 6, 0, "OVERHEAD" if axis == 1 else "SIDE VIEW", 18, MUTED, True
                )
                frame.paste(sub, (x + 335, y + 53))
                if axis == 2:
                    depth = max(0.0, world.start[2] - past[:, 3].min())
                    label(d, x + 341, y + 191, f"Max descent  {depth:.2f} m", 18, MUTED)
                message = status(row, u)
                if u >= outcome["time_s"] - 1e-6:
                    message = (
                        f"Home at {u:.1f} s"
                        if outcome["success"]
                        else f"Timeout at {u:.0f} s • zero confirmations"
                    )
                label(d, x + 12, y + 223, message, 22, color, True)
            label(
                d,
                22,
                675,
                "1× flight speed    /    Ring = entry    /    Lit replay camera    /    Amber marker requires an onboard bearing",
                20,
                MUTED,
            )
            movie.append_data(np.asarray(frame))
            if index == round((poster_time - 8) * FPS):
                frame.save(OUT / f"{title}.png")


if __name__ == "__main__":
    film("branch_dark", "Flat Branch", 31, 15)
    film("shaft_dark", "Vertical Shaft", 40, 20)
