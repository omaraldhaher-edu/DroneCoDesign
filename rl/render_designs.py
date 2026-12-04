"""Render still pictures of co-design finalists (same camera and scale for every design).

Geometry (arm length, prop diameter) comes from the simulator's own MJCF builder. Motor and battery
sizes are drawn for illustration only: motor radius scales with sqrt(max thrust), battery box volume
with energy (baseline = a 1300 mAh 6S pack). They do not change any dynamics.

    python -m rl.render_designs docs/rl_inner_loop/codesign/cont_big_laps10 --out docs/rl_inner_loop/codesign/renders
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sim"))

import mujoco
from PIL import Image

from codesign_sim.drone_model import DroneDesign, build_mjcf

BASE_THRUST, BASE_WH = 15.3736, 28.86
BATT_HALF = (0.036, 0.018, 0.017)  # half extents of the baseline pack, m


def scene_xml(x):
    arm, prop, thrust, wh = x
    xml = build_mjcf(DroneDesign(arm_length=arm, prop_radius=prop / 2, max_thrust=thrust), None, start_pos=(0, 0, 0.12))
    # light studio look
    xml = xml.replace('rgb1="0.45 0.62 0.85" rgb2="0.08 0.1 0.18"', 'rgb1="0.97 0.97 0.95" rgb2="0.97 0.97 0.95"')
    xml = xml.replace('rgb1="0.22 0.26 0.22" rgb2="0.17 0.2 0.17"', 'rgb1="0.93 0.93 0.91" rgb2="0.90 0.90 0.88"')
    xml = xml.replace('markrgb="0.3 0.35 0.3"', 'markrgb="0.85 0.85 0.83"')
    xml = xml.replace('texrepeat="40 40"', 'texrepeat="400 400"')
    # motors sized by thrust (visual only)
    k = (thrust / BASE_THRUST) ** 0.5
    xml = xml.replace('<geom type="cylinder" size="0.014 0.01" rgba="0.75 0.75 0.78 1"/>',
                      f'<geom type="cylinder" size="{0.014 * k:.4f} {0.01 * k:.4f}" rgba="0.62 0.64 0.68 1"/>')
    # more visible prop discs
    xml = xml.replace('rgba="0.1 0.6 1 0.35"', 'rgba="0.30 0.55 0.90 0.22"').replace('rgba="1 0.35 0.1 0.35"', 'rgba="0.90 0.45 0.20 0.22"')
    xml = xml.replace('castshadow="true"', 'castshadow="false"')
    xml = xml.replace('<headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/>', '<headlight ambient="0.45 0.45 0.45" diffuse="0.55 0.55 0.55"/>')
    # battery box on top of the core, volume ~ energy (visual only)
    s = (wh / BASE_WH) ** (1 / 3)
    bx, by, bz = (h * s for h in BATT_HALF)
    cz = 0.025
    batt = (f'      <geom name="battery" type="box" pos="-0.005 0 {cz + 0.02 + bz:.4f}" size="{bx:.4f} {by:.4f} {bz:.4f}" '
            f'mass="0" contype="0" conaffinity="0" rgba="0.95 0.72 0.15 1"/>\n')
    xml = re.sub(r'(\s*<geom name="canopy"[^>]*/>\n)', lambda m: "\n" + batt, xml, count=1)
    return xml


def render(x, w=900, h=700):
    model = mujoco.MjModel.from_xml_string(scene_xml(x))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (0, 0, 0.135)
    cam.distance, cam.azimuth, cam.elevation = 0.56, 210, -30
    r = mujoco.Renderer(model, h, w)
    opt = mujoco.MjvOption()
    r.update_scene(data, camera=cam, scene_option=opt)
    img = r.render()
    r.close()
    return Image.fromarray(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--out", default=str(ROOT / "docs" / "rl_inner_loop" / "codesign" / "renders"))
    a = ap.parse_args()
    fin = json.loads((Path(a.result_dir) / "finalists.json").read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    picks = {"baseline": next(f for f in fin if f["setting"] is None)}
    for f in fin:
        if f["label"].startswith("CMA-ES optimum"):
            picks[f["setting"]] = f
    for name, f in picks.items():
        p = out / f"{name}.png"
        render(f["x"]).save(p)
        print(name, [round(v, 3) for v in f["x"]], "->", p)


if __name__ == "__main__":
    main()
