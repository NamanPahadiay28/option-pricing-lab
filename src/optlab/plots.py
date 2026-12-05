"""Charts for the experiments (matplotlib, headless)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
SERIES = ["#2563eb", "#ea580c", "#16a34a", "#9333ea"]


def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)


def make_charts(res: dict[str, pd.DataFrame], out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    lc = res["lattice_convergence"]
    for i, (m, g) in enumerate(lc.groupby("method")):
        ax.loglog(g["steps"], g["abs_error"], marker="o", ms=3, color=SERIES[i], label=m)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Tree error vs steps (ATM call)", "steps", "absolute error ($)")

    ax = axes[0, 1]
    mcc = res["mc_convergence"]
    for i, (m, g) in enumerate(mcc.groupby("method", sort=False)):
        ax.loglog(g["paths"], g["rmse"], marker="o", ms=3, color=SERIES[i], label=m)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Monte Carlo RMSE vs paths", "paths", "RMSE ($)")

    ax = axes[1, 0]
    gp = res["greek_profiles"]
    for i, (T, g) in enumerate(gp.groupby("T")):
        ax.plot(g["spot"], g["gamma"], color=SERIES[i], label=f"T = {T:g}y")
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Gamma concentrates around the strike as expiry nears", "spot", "gamma")

    ax = axes[1, 1]
    eb = res["exercise_boundary"]
    ax.plot(eb["time_to_expiry"], eb["boundary"], color=SERIES[0])
    ax.axhline(100, color=MUTED, lw=0.8, ls="--")
    _style(ax, "American put: exercise when spot falls below this line", "time to expiry (years)", "critical spot")

    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=130)
    plt.close(fig)
