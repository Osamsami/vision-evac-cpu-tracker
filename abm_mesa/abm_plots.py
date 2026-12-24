"""Draw Mesa plots from reproduced tables when available, or from the original archive.

Usage:
    python -m abm_mesa.abm_plots
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .abm_measure import ARCHIVE_DIR, OUT_DIR

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
COLORS = {"h0": BLUE, "h1": ORANGE}
NAMES = {"h0": "normal (h0)", "h1": "hurried (h1)"}
LABELS = {"flow_per_s": "Flow", "last_crossing_s": "Evacuation time", "front_density": "Density in front",
          "front_speed": "Speed in front", "door_speed": "Speed at door", "exit_speed": "Speed at exit"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlelocation": "left", "axes.titlesize": 11, "savefig.dpi": 200})


def save(fig: plt.Figure, name: str) -> None:
    folder = OUT_DIR / "plots"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / name, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", folder / name)


def read_results(name: str) -> pd.DataFrame:
    reproduced = OUT_DIR / name
    return pd.read_csv(reproduced if reproduced.is_file() else ARCHIVE_DIR / name)


def plot_validation_curve() -> None:
    d = read_results("validation_crossings.csv")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for seed, g in d[d["source"] == "simulation"].groupby("seed"):
        ax.step(g["time_s"], np.arange(1, len(g) + 1), where="post", color=BLUE, lw=1, alpha=0.45,
                label="Simulation, one line per seed" if seed == d["seed"].max() else None)
    g = d[d["source"] == "ground_truth"]
    ax.step(g["time_s"], np.arange(1, len(g) + 1), where="post", color=INK, lw=2, label="Ground truth")
    ax.set(xlabel="Time (s)", ylabel="People through the entrance", xlim=0, ylim=0,
           title="Validation on the 0.8 m run (4D030), not used for calibration")
    ax.legend(loc="lower right")
    save(fig, "validation_w080.png")


def plot_errors() -> None:
    d = read_results("validation.csv")
    d = d[d["measure"].isin(LABELS)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, sharex=True)
    for ax, role, title in zip(axes, ["calibration", "held_out"], ["Runs used for calibration", "Held-out runs"]):
        for shift, (motivation, g) in zip((-0.13, 0.13), d[d["role"] == role].groupby("motivation")):
            y = g["measure"].map(list(LABELS).index) + shift
            ax.scatter(g["error_pct"], y, s=42, color=COLORS[motivation], edgecolor="white", lw=0.8,
                       label=NAMES[motivation], zorder=3)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set(title=title, xlabel="Error of the simulated mean (%)")
    axes[0].set_yticks(range(len(LABELS)), LABELS.values())
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "validation_errors.png")


def plot_width(column: str, label: str, title: str, name: str) -> None:
    sim = read_results("width_experiment.csv")
    real = read_results("ground_truth_measures.csv")
    if column == "last_crossing_s":
        real = real[real["n_people"].between(126, 137)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, sharex=True)
    for ax, length in zip(axes, (0.2, 2.0)):
        ax.axvspan(1.6, 2.05, color="#f4f4f4", zorder=0)
        for motivation in COLORS:
            color = COLORS[motivation]
            s = sim[(sim["motivation"] == motivation) & (sim["length_m"] == length)].groupby("width_m")[column]
            ax.plot(s.mean().index, s.mean(), color=color, lw=2, label=f"Simulation, {NAMES[motivation]}")
            ax.fill_between(s.mean().index, s.min(), s.max(), color=color, alpha=0.18, lw=0)
            r = real[(real["motivation"] == motivation) & (real["length_m"] == length)]
            ax.scatter(r["width_m"], r[column], s=55, color=color, edgecolor="white", lw=1, zorder=4,
                       label=f"Experiment, {NAMES[motivation]}")
        ax.set(title=f"Neck length {length} m", xlabel="Neck width (m)", xlim=(0.55, 2.05), ylim=0)
        ax.text(1.62, 0.02, "no experiment", color=MUTED, fontsize=8, transform=ax.get_xaxis_transform())
    axes[0].set_ylabel(label)
    axes[0].legend(fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, name)


def main() -> None:
    plot_validation_curve()
    plot_errors()
    plot_width("flow_per_s", "Flow (people per second)", "A wider neck lets more people through per second",
               "width_flow.png")
    plot_width("last_crossing_s", "Time until the last person enters (s)",
               "Time to clear about 130 people", "width_time.png")


if __name__ == "__main__":
    main()
