"""Draw the single-cell hardware selection figures from the archived results."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from .reliable_hardware import read_json
from .validation import RETIME_MULTIPLIERS


def training_plot(directory):
    selection = read_json(directory / "selection.json")
    rows = selection["ranking"]
    plans = read_json(directory / "plans.json")
    scores = [[v["successes"] for v in r["pace_scores"]] for r in rows]
    count = len(read_json(directory / "protocol.json")["training"])
    cmap = LinearSegmentedColormap.from_list("completion", ["#f4f6f7", "#9dcfc8", "#12635c"])
    fig, ax = plt.subplots(figsize=(8.4, .31 * len(rows) + 2.1))
    fig.subplots_adjust(left=.49, right=.96, bottom=.07, top=.855)
    fig.suptitle("Training completions across the hardware catalog",
                 x=.035, y=.98, ha="left", weight="bold", fontsize=15)
    fig.text(.035, .928, f"Each cell counts finishes in {count} shared scenarios. An outline marks the selected pace.",
             fontsize=10)
    labels = []
    ax.imshow(scores, cmap=cmap, vmin=0, vmax=count, aspect="auto", interpolation="nearest")
    for i, (row, plan) in enumerate(zip(rows, plans, strict=True)):
        hardware = row["hardware"]
        motor, prop = hardware["propulsion_pair_id"].split("_")[-2:]
        battery = hardware["battery_id"].split("_")[1]
        arm = plan["request"]["vehicle"]["arm_length_m"] * 1000
        labels.append(f'{row["rank"]:>2}    {row["nominal_time_s"]:5.3f} s    {motor}/{prop.upper():<7} {battery:>4}    {arm:3.0f}')
        for j, value in enumerate(scores[i]):
            if RETIME_MULTIPLIERS[j] == row["multiplier"]:
                ax.add_patch(Rectangle((j-.46, i-.44), .92, .88, fill=False,
                                       edgecolor="#162e3b", linewidth=1.7))
            ax.text(j, i, str(value), ha="center", va="center",
                    color="white" if value >= .75*count else "#233c46", fontsize=10)
    ax.set_yticks(range(len(rows)), labels, fontfamily="monospace", fontsize=9)
    ax.set_xticks(range(len(RETIME_MULTIPLIERS)), [f"{v:g}×" for v in RETIME_MULTIPLIERS])
    ax.xaxis.tick_top()
    ax.set_xlabel("Multiplier on the original target lap time", labelpad=9)
    fig.text(.465, .887, "Nominal rank/time   ·   Motor KV/prop   ·   mAh   ·   Arm (mm)",
             ha="right", fontsize=8)
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig


def holdout_plot(directory):
    rows = sorted(read_json(directory / "holdout_summary.json"),
                  key=lambda r: (r["rank"], r["pace"] != "original"))
    selection = read_json(directory / "selection.json")
    fixed, = (r["rank"] for r in selection["ranking"] if r["role"] == "Fixed hardware")
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11, 2.4 + .55 * len(rows)),
                             gridspec_kw={"width_ratios": [1.4, 1, 1]})
    fig.subplots_adjust(left=.25, right=.97, top=1-1.05/fig.get_figheight(),
                        bottom=.50/fig.get_figheight(), wspace=.30)
    fig.suptitle("Frozen hardware and pace on fresh scenarios", x=.04, y=.98,
                 ha="left", weight="bold", fontsize=15)
    fig.text(.04, 1-.49/fig.get_figheight(),
             "Completion bars show 95% Wilson intervals. Time and energy are medians of completed laps.",
             fontsize=10)
    labels = []
    for i, row in enumerate(rows):
        rank = row["rank"]
        role = "Nominal winner" if rank == 1 else "Fixed baseline" if rank == fixed else f"Nominal rank {rank}"
        if rank == 1:
            role = "Winner, original" if row["pace"] == "original" else "Winner, retimed"
        labels.append(f'{role}  ·  {row["target_s"]:.2f} s target')
        color = {1: "#156a8d", fixed: "#b25418"}.get(rank, "#247b71")
        if row["pace"] == "original":
            color = "#8a9296"
        bounds = row["wilson_95"] or row["observed_success_fraction_bounds"]
        frac = row["successes"] / row["trials"]
        axes[0].hlines(i, *bounds, linewidth=2.3, color=color)
        axes[0].scatter(frac, i, color=color, zorder=3, s=33)
        axes[0].annotate(f'{row["successes"]}/{row["trials"]}', (frac, i), xytext=(0, 6),
                         textcoords="offset points", ha="center", fontsize=8)
        for ax, key in zip(axes[1:], ("lap_time_s", "lap_energy_wh"), strict=True):
            value = row["medians_given_success"][key]
            if value is not None:
                ax.scatter(value, i, color=color, zorder=3, s=33)
                ax.annotate(f"{value:.2f}", (value, i), xytext=(0, 6), textcoords="offset points",
                            ha="center", fontsize=8)
    axes[0].set_yticks(range(len(rows)), labels, fontsize=9)
    axes[0].set_ylim(len(rows)-.4, -.75)
    axes[0].set_xlim(-.06, 1.06)
    axes[0].xaxis.set_major_formatter(PercentFormatter(1.))
    for ax, title in zip(axes, ("Laps completed", "Lap time (s)", "Estimated energy (Wh)"), strict=True):
        ax.set_title(title, loc="left", fontsize=10, pad=8)
        ax.tick_params(length=0)
        ax.grid(axis="x", color="#d9e1e5")
        ax.set_axisbelow(True)
        ax.margins(x=.20)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#b9c3c9")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New figure directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for name, draw in (("training", training_plot), ("holdout", holdout_plot)):
        fig = draw(args.study)
        for extension in ("png", "svg"):
            fig.savefig(args.output / f"{name}.{extension}", dpi=180)
        plt.close(fig)
