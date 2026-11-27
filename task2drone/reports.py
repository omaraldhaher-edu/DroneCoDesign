"""Optional headless Matplotlib reports; never imported by the optimization core."""

from pathlib import Path

from .search import OptimizationRun, pareto_front


def plot_benchmark(result: dict, runs: list[tuple[float, OptimizationRun]], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    colors = {"exhaustive": "#475569", "random": "#d97706", "evolutionary": "#2563eb"}
    objective = result["objective"]
    label = {"time_s": "Lap time (s)", "energy_wh": "Mission energy (Wh)", "cost_usd": "Cost (USD)"}[objective]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=160)
        fig.savefig(output / f"{name}.svg")
        plt.close(fig)

    budgets = sorted(result["budgets_usd"])
    fig, axes = plt.subplots(1, len(budgets), figsize=(5 * len(budgets), 4), squeeze=False)
    for axis, budget in zip(axes[0], budgets):
        has_feasible = False
        for current, run in runs:
            if current == budget:
                points = [point for point in run.progress if point.best_objective is not None]
                has_feasible = has_feasible or bool(points)
                axis.step([p.backend_evaluations for p in points], [p.best_objective for p in points],
                          where="post", alpha=0.6, color=colors[run.config.method],
                          label=run.config.method if run.config.optimizer_seed == result["optimizer_seeds"][0] else None)
        baseline = next(b for b in result["baselines"] if b["budget_usd"] == budget)["objective"]
        if baseline is not None:
            axis.axhline(baseline, color="#be123c", linestyle="--", label="fixed hardware")
        if not has_feasible:
            axis.text(0.5, 0.5, "No feasible design found", ha="center", transform=axis.transAxes)
            axis.set_xlim(0, result["max_evaluations_per_search"])
            axis.set_yticks([])
        axis.set(title=f"Hardware budget ${budget:g}", xlabel="Uncached evaluator calls", ylabel=label)
        axis.grid(alpha=0.2)
        axis.legend()
    fig.suptitle("Synthetic mock: convergence across optimizer seeds")
    save(fig, "convergence")

    fig, axis = plt.subplots(figsize=(7, 4))
    for method in dict.fromkeys(run.config.method for _, run in runs):
        rows = sorted([row for row in result["aggregates"] if row["method"] == method
                       and row["best_objective_mean"] is not None], key=lambda row: row["budget_usd"])
        axis.errorbar([r["budget_usd"] for r in rows], [r["best_objective_mean"] for r in rows],
                      yerr=[r["best_objective_std"] for r in rows], marker="o", capsize=4,
                      color=colors[method], label=method)
    axis.set(title="Synthetic mock: best feasible objective (mean ± population SD)", xlabel="Budget (USD)", ylabel=label)
    axis.grid(alpha=0.2)
    axis.legend()
    save(fig, "budget_sweep")

    # Constraints differ across budgets, so plot the visited feasible frontier
    # only within the largest-budget mission, never merge incompatible studies.
    trials = [trial for budget, run in runs if budget == max(budgets) for trial in run.trials]
    unique = {trial.candidate: trial for trial in trials if trial.feasible}
    front = pareto_front(list(unique.values()), ("time_s", "energy_wh"))
    fig, axis = plt.subplots(figsize=(7, 4))
    scatter = axis.scatter([t.objective_value("time_s") for t in unique.values()],
                          [t.objective_value("energy_wh") for t in unique.values()],
                          c=[t.vehicle.cost_usd for t in unique.values()], cmap="viridis")
    if unique:
        fig.colorbar(scatter, ax=axis, label="Hardware cost (USD)")
    axis.plot([t.objective_value("time_s") for t in front], [t.objective_value("energy_wh") for t in front],
              color="#be123c", marker="o", label="visited nondominated designs")
    axis.set(title=f"Synthetic mock: visited frontier, ${max(budgets):g} budget",
             xlabel="Lap time (s)", ylabel="Mission energy (Wh)")
    axis.grid(alpha=0.2)
    axis.legend()
    save(fig, "pareto")
