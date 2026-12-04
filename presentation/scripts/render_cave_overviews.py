"""Render audience cutaways from the collision geometry used in each recorded run."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from render_comparisons import font as display_font

from task2drone.cave_live import LiveSpec, generate_cave


def render(world, output):
    flat = world.spec.layout == "branch"
    elevation = np.deg2rad(56 if flat else 22)
    azimuth = np.deg2rad(-78)
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0])
    up = np.array(
        [
            -np.cos(azimuth) * np.sin(elevation),
            -np.sin(azimuth) * np.sin(elevation),
            np.cos(elevation),
        ]
    )
    camera = np.cross(right, up)
    projection = np.stack((right, -up), axis=1)

    faces = []
    rock = world.solid
    # Retain the floor and far walls so even the bottom of the shaft is visible.
    for axis, direction, brightness in [(2, -1, 1.04), (1, 1, 0.78), (0, -1, 0.68)]:
        mask = ~rock & np.roll(rock, -direction, axis=axis)
        corners = np.zeros((4, 3))
        corners[:, axis] = int(direction > 0)
        corners[:, np.arange(3) != axis] = [(0, 0), (1, 0), (1, 1), (0, 1)]
        for cell in np.argwhere(mask):
            polygon = (cell + corners) * world.resolution
            center = polygon.mean(axis=0)
            tint = np.clip((center[2] - 1) / 6, 0, 1)
            base = np.array([54, 100, 122]) + tint * np.array([92, 66, 43])
            variation = 0.024 * np.sin(cell @ [14.3, 74.7, 22.2])
            color = tuple((base * (brightness + variation)).astype(int))
            faces.append((center @ camera, polygon @ projection, color))
    coords = np.concatenate([poly for _, poly, _ in faces])
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    width, height = 1640, 870
    scale = min((width - 100) / (hi - lo)[0], (height - 210) / (hi - lo)[1])

    def pixel(coords):
        return (coords - (lo + hi) / 2) * scale + [width / 2, height / 2 + 26]

    image = Image.new("RGB", (width, height), "#192b39")
    draw = ImageDraw.Draw(image)
    for _, polygon, color in sorted(faces, key=lambda face: face[0]):
        draw.polygon([tuple(p) for p in pixel(polygon)], fill=color)

    font = display_font(68, bold=True)
    for point, label, color, side in [
        (world.start, "Entry", "#82eee3", -1),
        (world.target, "Target", "#ffd879", 1),
    ]:
        x, y = pixel(point @ projection)
        # Leaders terminate at the true 3-D positions, including the lower chamber.
        tx = int(max(52, x - 75) if side == -1 else min(width - 52, x + 70))
        ty = max(60, int(y - 150))
        anchor = "la" if side == -1 else "ra"
        box = draw.textbbox((tx, ty), label, font=font, anchor=anchor)
        bx = max(box[0] + 20, min(x, box[2] - 20))
        draw.line([(bx, box[3] + 8), (x, y)], fill="#142533", width=12)
        draw.line([(bx, box[3] + 8), (x, y)], fill=color, width=6)
        draw.rounded_rectangle(
            (box[0] - 13, box[1] - 10, box[2] + 13, box[3] + 10),
            radius=12,
            fill="#192b39",
        )
        draw.text((tx, ty), label, font=font, anchor=anchor, fill=color)
        draw.ellipse(
            (x - 19, y - 19, x + 19, y + 19), fill="#192b39", outline=color, width=6
        )
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color)
    image.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", nargs="?", type=Path, default=Path("runs/cave_sensor_comparison")
    )
    folder = parser.parse_args().folder
    for case, name in [
        ("branch_dark", "Flat Branch"),
        ("shaft_dark", "Vertical Shaft"),
    ]:
        specs = []
        for recording in sorted(folder.glob(f"{case}_*.json.gz")):
            with gzip.open(recording, "rt") as source:
                specs.append(LiveSpec(**json.load(source)["spec"]))
        if len(specs) != 4 or len(set(specs)) != 1:
            raise ValueError(f"Expected four matched runs for {case}")
        render(generate_cave(specs[0]), folder / f"{name} Overview.png")
