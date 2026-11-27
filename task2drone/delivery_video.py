"""Render a top-down playback of recorded delivery telemetry."""

import numpy as np

from .delivery import HOME, PICKUP
from .tracks import track_profile


def render_video(artifact, output, *, fps=24):
    import imageio_ffmpeg
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation

    if fps <= 0:
        raise ValueError("video frame rate must be positive")
    outcome = artifact.outcome
    mission = artifact.request.mission
    profile = track_profile(mission.environment_id)
    _, track = profile.build()
    events = {event.name: event for event in outcome.events}
    attached = events["payload_attached"].time_s
    detached = events["payload_detached"].time_s
    home_dwell = events["home_dwell_started"].time_s
    drop_dwell = events["delivery_dwell_started"].time_s
    pickup_dwell = events["pickup_dwell_started"].time_s
    samples = outcome.trajectory
    time = np.array([sample.time_s for sample in samples])
    position = np.array([sample.position_m for sample in samples])
    speed = np.linalg.norm(np.array([sample.velocity_m_s for sample in samples]), axis=1)
    energy = np.array([sample.energy_wh for sample in samples])
    colors = ("#4a5ba8", "#ca5a20", "#177969")
    masks = (time <= attached, (attached <= time) & (time <= detached), detached <= time)
    fig = plt.figure(figsize=(12.8, 7.2), facecolor="white")
    fig.text(.07, .94, "Pickup, delivery and return", fontsize=28, weight="bold", color="#192336")
    fig.text(.07, .89, f"{mission.payload_mass_kg*1000:g} g cargo  ·  {profile.bottleneck_inner_m:g} m opening",
             fontsize=15, color="#434e63")
    fig.text(.07, .038, "Recorded MuJoCo trajectory  ·  Top view  ·  Playback at mission speed",
             fontsize=10, color="#434e63")
    route = fig.add_axes((.08, .15, .51, .66))
    timeline = fig.add_axes((.65, .19, .30, .295))
    route.plot(*position[:, :2].T, color="#e2e6ec", linewidth=2.2)
    for index, gate in enumerate(track.gates):
        lateral = np.array([-np.sin(gate.yaw), np.cos(gate.yaw)])
        center = np.asarray(gate.pos[:2])
        bar = gate.inner/2 * lateral
        route.plot(*np.array([center-bar, center+bar]).T, linewidth=5,
                   color="#263145" if index == 2 else "#a6aebd", solid_capstyle="round")
        route.annotate(f"{index}", center+bar, xytext=(6, 8), textcoords="offset points",
                       fontsize=11, weight="bold")
    drop = events["payload_detached"].position_m
    for (x, y, _), label, xytext, align in (
        (PICKUP, "Pickup", (-7, 7), "right"), (drop, "Delivery", (9, 7), "left"),
        (HOME, "Home", (7, -12), "left"),
    ):
        route.scatter(x, y, color="#263145", s=33)
        route.annotate(label, (x, y), textcoords="offset points", xytext=xytext,
                       fontsize=11, weight="bold", ha=align)
    route.set(xlim=(-7.1, 7.1), ylim=(-3.6, 3.45), aspect="equal", xlabel="x [m]", ylabel="y [m]")
    for start, end in ((pickup_dwell, attached), (drop_dwell, detached), (home_dwell, outcome.time_s)):
        timeline.axvspan(start, end, color="#eef1f7", zorder=0)
    timeline.plot(time, speed, color="#e2e6ec", lw=1.6)
    timeline.set(xlim=(0, outcome.time_s), ylim=(0, max(speed)*1.12), xlabel="Mission time [s]",
                 ylabel="Speed [m/s]")
    for axes in (timeline, route):
        axes.spines[["top", "right"]].set_visible(False)
        axes.spines[["left", "bottom"]].set_color("#a6aebd")
        axes.set_axisbelow(True)
        axes.grid(color="#eceff4", lw=.7)
    route_lines = [route.plot([], [], color=color, linewidth=2.5)[0] for color in colors]
    speed_lines = [timeline.plot([], [], color=color, linewidth=1.6)[0] for color in colors]
    cursor = route.scatter([], [], s=105, color=colors[0], edgecolor="white", linewidth=1.4, zorder=5)
    progress = timeline.axvline(0, color="#586478", lw=1)
    state = fig.text(.65, .770, "", fontsize=18, weight="bold", color="#192336")
    metrics = fig.text(.65, .585, "", fontsize=13, color="#434e63", linespacing=1.7)
    gate_times = [events[f"gate_{i}"].time_s for i in range(6)]

    def draw(frame):
        t = min(frame/fps, outcome.time_s)
        upto = min(np.searchsorted(time, t, side="right"), len(time))
        for mask, route_line, speed_line in zip(masks, route_lines, speed_lines):
            active = mask[:upto]
            route_line.set_data(*position[:upto, :2][active].T)
            speed_line.set_data(time[:upto][active], speed[:upto][active])
        cursor.set_offsets(position[upto-1, :2])
        cursor.set_facecolor(colors[0 if t < attached else 1 if t < detached else 2])
        progress.set_xdata([t, t])
        phase = ("Approach pickup" if t < pickup_dwell else "Pickup dwell" if t < attached else
                 "Carry payload" if t < drop_dwell else "Dropoff dwell" if t < detached else
                 "Return home" if t < home_dwell else "Home dwell" if t < outcome.time_s else "Mission complete")
        state.set_text(phase)
        passed = int(np.searchsorted(gate_times, t, side="right"))
        metrics.set_text(f"{t:5.2f} s elapsed\n{passed} / 6 ordered gates\n{energy[upto-1]:.2f} Wh estimated use")

    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    frames = range(int(np.ceil(outcome.time_s * fps)) + 1 + fps // 2)
    animation = FuncAnimation(fig, draw, frames=frames, interval=1000/fps)
    try:
        animation.save(output, writer=FFMpegWriter(fps=fps, codec="libx264",
                                                  extra_args=["-pix_fmt", "yuv420p"]), dpi=100)
    finally:
        plt.close(fig)
