"""
Visualizations Module.
Generates density heatmaps, flow rate comparisons, and trajectory plots.
"""

import os
from typing import Optional, Tuple
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

# Standard plot formatting
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def plot_density_heatmap(
    df_gt: pd.DataFrame,
    df_pred: pd.DataFrame,
    output_path: Optional[str] = "results/plots/density_heatmap.png",
    x_range: Tuple[float, float] = (-1.5, 2.5),
    y_range: Tuple[float, float] = (-1.2, 1.2),
    grid_res: float = 0.05,
    sigma: float = 1.5,
    show: bool = False,
) -> plt.Figure:
    """
    2D spatial density heatmap comparing Ground Truth vs Predicted bottleneck congestion.
    """
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True, constrained_layout=True)

    x_bins = np.arange(x_range[0], x_range[1] + grid_res, grid_res)
    y_bins = np.arange(y_range[0], y_range[1] + grid_res, grid_res)

    # Ground Truth 2D histogram
    gt_valid = df_gt[
        (df_gt["x"] >= x_range[0]) & (df_gt["x"] <= x_range[1]) &
        (df_gt["y"] >= y_range[0]) & (df_gt["y"] <= y_range[1])
    ]
    h_gt, _, _ = np.histogram2d(gt_valid["x"], gt_valid["y"], bins=[x_bins, y_bins])
    h_gt_smooth = gaussian_filter(h_gt.T, sigma=sigma)

    # Predicted 2D histogram
    pred_valid = df_pred[
        (df_pred["x"] >= x_range[0]) & (df_pred["x"] <= x_range[1]) &
        (df_pred["y"] >= y_range[0]) & (df_pred["y"] <= y_range[1])
    ]
    h_pred, _, _ = np.histogram2d(pred_valid["x"], pred_valid["y"], bins=[x_bins, y_bins])
    h_pred_smooth = gaussian_filter(h_pred.T, sigma=sigma)

    vmax = max(h_gt_smooth.max(), h_pred_smooth.max(), 1.0)

    for ax, data, title in zip(
        axes,
        [h_gt_smooth, h_pred_smooth],
        ["Ground Truth (PeTrack)", "Predicted (YOLOv8 + ByteTrack CPU)"],
    ):
        im = ax.imshow(
            data,
            extent=[x_range[0], x_range[1], y_range[0], y_range[1]],
            origin="lower",
            cmap="inferno",
            vmin=0,
            vmax=vmax,
            aspect="auto",
        )

        # Bottleneck corridor walls
        corridor = patches.Rectangle(
            (0.0, -0.6), 2.0, 1.2,
            linewidth=2.2, edgecolor="#00FFAA", facecolor="none", linestyle="--"
        )
        ax.add_patch(corridor)

        # Entrance and exit lines
        ax.axvline(0.0, color="#FF9900", linewidth=2.0, linestyle=":", label="Entrance (x=0.0m)")
        ax.axvline(2.0, color="#33FF33", linewidth=2.0, linestyle="-.", label="Exit (x=2.0m)")

        # Funnel walls
        ax.plot([-1.5, 0.0], [-1.2, -0.6], color="white", linewidth=2, linestyle="-")
        ax.plot([-1.5, 0.0], [1.2, 0.6], color="white", linewidth=2, linestyle="-")

        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xlabel("Corridor Longitudinal Axis x (m)")
        ax.set_xlim(x_range)
        ax.set_ylim(y_range)

        ax.annotate(
            "Flow Direction",
            xy=(1.5, 0.95), xytext=(0.2, 0.95),
            arrowprops=dict(facecolor="cyan", shrink=0.05, width=2, headwidth=8),
            color="cyan", fontweight="bold", fontsize=10
        )

    axes[0].set_ylabel("Lateral Position y (m)")
    cbar = fig.colorbar(im, ax=axes, orientation="vertical", fraction=0.025, pad=0.03)
    cbar.set_label("Pedestrian Density Intensity", rotation=270, labelpad=18)
    axes[0].legend(loc="lower left", framealpha=0.85)

    plt.suptitle("Bottleneck Spatial Density: Ground Truth vs ByteTrack", y=1.03, fontsize=14, fontweight="bold")

    if output_path:
        fig.savefig(output_path, bbox_inches="tight", dpi=300)
    if show:
        plt.show()

    return fig


def plot_flow_rate_comparison(
    flow_df: pd.DataFrame,
    output_path: Optional[str] = "results/plots/flow_rate_comparison.png",
    mae: float = 0.0,
    show: bool = False,
) -> plt.Figure:
    """
    Compares Ground Truth vs Predicted flow rate over time.
    """
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)

    t = flow_df["time_sec"].values
    gt = flow_df["flow_gt"].values
    pred = flow_df["flow_pred"].values

    ax.plot(t, gt, color="#1f77b4", linewidth=2.5, marker="o", markersize=5, label="Ground Truth Flow $J_{GT}$")
    ax.plot(t, pred, color="#ff7f0e", linewidth=2.2, linestyle="--", marker="s", markersize=5, label="Predicted Flow $J_{pred}$")

    ax.fill_between(t, gt, pred, color="gray", alpha=0.2, label=f"Discrepancy (MAE = {mae:.2f} peds/s)")

    ax.set_title("Bottleneck Flow Rate Over Time ($J$)", fontweight="bold", pad=12)
    ax.set_xlabel("Elapsed Time (s)")
    ax.set_ylabel("Flow Rate $J$ (persons / s)")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_ylim(bottom=0)

    if len(gt) > 0:
        max_idx = int(np.argmax(gt))
        ax.annotate(
            f"Peak GT Flow: {gt[max_idx]:.2f} peds/s",
            xy=(t[max_idx], gt[max_idx]),
            xytext=(t[max_idx] + 0.5, gt[max_idx] + 0.4),
            arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.5),
            fontweight="bold", color="#1f77b4"
        )

    if output_path:
        fig.savefig(output_path, bbox_inches="tight", dpi=300)
    if show:
        plt.show()

    return fig


def plot_trajectory_comparison(
    df_gt: pd.DataFrame,
    df_pred: pd.DataFrame,
    output_path: Optional[str] = "results/plots/trajectory_comparison.png",
    sample_size: int = 12,
    show: bool = False,
) -> plt.Figure:
    """
    Plots sample Ground Truth trajectories vs Predicted trajectories on a 2D plane.
    """
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True, constrained_layout=True)

    gt_traversed = df_gt[(df_gt["x"] >= 0.0) & (df_gt["x"] <= 1.8)]["id"].unique()
    sample_gt_ids = gt_traversed[:sample_size] if len(gt_traversed) >= sample_size else df_gt["id"].unique()[:sample_size]

    pred_traversed = df_pred[(df_pred["x"] >= -0.2) & (df_pred["x"] <= 1.8)]["track_id"].unique()
    sample_pred_ids = pred_traversed[:sample_size] if len(pred_traversed) >= sample_size else df_pred["track_id"].unique()[:sample_size]

    cmap = matplotlib.colormaps["tab20"].resampled(max(len(sample_gt_ids), len(sample_pred_ids), 1))

    # Left: Ground Truth
    ax0 = axes[0]
    for i, pid in enumerate(sample_gt_ids):
        traj = df_gt[df_gt["id"] == pid].sort_values("frame")
        color = cmap(i)
        ax0.plot(traj["x"], traj["y"], color=color, linewidth=1.8, alpha=0.85)
        ax0.scatter(traj["x"].iloc[0], traj["y"].iloc[0], color=color, s=30, marker="o", edgecolors="k")
        ax0.scatter(traj["x"].iloc[-1], traj["y"].iloc[-1], color=color, s=40, marker="X", edgecolors="k")

    # Right: Predicted
    ax1 = axes[1]
    for i, tid in enumerate(sample_pred_ids):
        traj = df_pred[df_pred["track_id"] == tid].sort_values("frame")
        color = cmap(i)
        ax1.plot(traj["x"], traj["y"], color=color, linewidth=1.8, alpha=0.85)
        ax1.scatter(traj["x"].iloc[0], traj["y"].iloc[0], color=color, s=30, marker="o", edgecolors="k")
        ax1.scatter(traj["x"].iloc[-1], traj["y"].iloc[-1], color=color, s=40, marker="X", edgecolors="k")

    for ax, title in zip(axes, ["Ground Truth Trajectories (PeTrack)", "Predicted Trajectories (ByteTrack)"]):
        corridor = patches.Rectangle(
            (0.0, -0.6), 2.0, 1.2,
            linewidth=2.0, edgecolor="red", facecolor="#FFCCCC", alpha=0.3, label="Corridor"
        )
        ax.add_patch(corridor)
        ax.axvline(0.0, color="orange", linestyle="--", linewidth=1.8, label="Entrance (x=0m)")
        ax.axvline(2.0, color="green", linestyle="--", linewidth=1.8, label="Exit (x=2m)")

        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xlabel("Corridor Longitudinal Axis x (m)")
        ax.set_xlim(-2.0, 2.5)
        ax.set_ylim(-1.5, 1.5)

    axes[0].set_ylabel("Lateral Position y (m)")
    axes[0].legend(loc="lower left", framealpha=0.9)

    plt.suptitle("2D Trajectory Comparison: Ground Truth vs ByteTrack", y=1.03, fontsize=14, fontweight="bold")

    if output_path:
        fig.savefig(output_path, bbox_inches="tight", dpi=300)
    if show:
        plt.show()

    return fig
