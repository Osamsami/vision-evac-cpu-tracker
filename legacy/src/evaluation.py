"""
Evaluation Metrics Module.
Calculates CLEAR MOT metrics (MOTA, MOTP, IDF1) and crowd physics metrics (density, flow rate).
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Any, List, Optional
import motmetrics as mm


def load_ground_truth(
    txt_path: str,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
) -> pd.DataFrame:
    """
    Parses Jülich 2021 trajectory .txt file.
    Columns: id, frame, x, y, z, markerID
    """
    df = pd.read_csv(
        txt_path,
        sep=r"\s+",
        comment="#",
        names=["id", "frame", "x", "y", "z", "markerID"],
    )
    if frame_start is not None:
        df = df[df["frame"] >= frame_start]
    if frame_end is not None:
        df = df[df["frame"] <= frame_end]
    return df


def compute_mot_metrics(
    df_gt: pd.DataFrame,
    df_pred: pd.DataFrame,
    max_distance_m: float = 1.0,
    corridor_x_min: float = -0.5,
    corridor_x_max: float = 2.2,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Calculates academic CLEAR MOT metrics: MOTA, MOTP, IDF1, False Positives, Misses, Switches.
    Uses Euclidean distance in world meters within the active observation/bottleneck zone.
    """
    # Restrict to comparable zone and overlapping frames
    frames = sorted(set(df_pred["frame"].unique()).intersection(set(df_gt["frame"].unique())))
    if not frames:
        raise ValueError("No overlapping frames found between ground truth and predictions.")

    acc = mm.MOTAccumulator(auto_id=True)

    gt_sub = df_gt[(df_gt["x"] >= corridor_x_min) & (df_gt["x"] <= corridor_x_max)]
    pred_sub = df_pred[(df_pred["x"] >= corridor_x_min) & (df_pred["x"] <= corridor_x_max)]

    for f in frames:
        f_gt = gt_sub[gt_sub["frame"] == f]
        f_pred = pred_sub[pred_sub["frame"] == f]

        gt_ids = f_gt["id"].tolist()
        pred_ids = f_pred["track_id"].tolist()

        if len(gt_ids) == 0 and len(pred_ids) == 0:
            continue

        gt_pts = f_gt[["x", "y"]].values
        pred_pts = f_pred[["x", "y"]].values

        if len(gt_pts) > 0 and len(pred_pts) > 0:
            # Distance matrix in meters
            dists = mm.distances.norm2squared_matrix(gt_pts, pred_pts, max_d2=max_distance_m**2)
            # convert squared distances to Euclidean
            dists = np.sqrt(dists)
        else:
            dists = np.empty((len(gt_ids), len(pred_ids)))

        acc.update(gt_ids, pred_ids, dists)

    mh = mm.metrics.create()
    summary = mh.compute(
        acc,
        metrics=[
            "num_frames",
            "mota",
            "motp",
            "idf1",
            "idp",
            "idr",
            "mostly_tracked",
            "partially_tracked",
            "mostly_lost",
            "num_false_positives",
            "num_misses",
            "num_switches",
            "num_fragmentations",
        ],
        name="CPU_ByteTrack",
    )

    metrics_dict = {
        "MOTA (%)": round(float(summary.loc["CPU_ByteTrack", "mota"]) * 100.0, 2),
        "MOTP (m)": round(float(summary.loc["CPU_ByteTrack", "motp"]), 3),
        "IDF1 (%)": round(float(summary.loc["CPU_ByteTrack", "idf1"]) * 100.0, 2),
        "IDP (%)": round(float(summary.loc["CPU_ByteTrack", "idp"]) * 100.0, 2),
        "IDR (%)": round(float(summary.loc["CPU_ByteTrack", "idr"]) * 100.0, 2),
        "False Positives": int(summary.loc["CPU_ByteTrack", "num_false_positives"]),
        "Misses": int(summary.loc["CPU_ByteTrack", "num_misses"]),
        "ID Switches": int(summary.loc["CPU_ByteTrack", "num_switches"]),
        "Track Fragmentations": int(summary.loc["CPU_ByteTrack", "num_fragmentations"]),
    }

    return metrics_dict, summary


def compute_crowd_physics_metrics(
    df_gt: pd.DataFrame,
    df_pred: pd.DataFrame,
    corridor_x_range: Tuple[float, float] = (0.0, 2.0),
    corridor_y_range: Tuple[float, float] = (-0.6, 0.6),
    bottleneck_line_x: float = 1.0,
    fps: float = 25.0,
    window_sec: float = 1.0,
) -> Dict[str, Any]:
    """
    Computes Crowd Physics Metrics:
    1. Bottleneck Area & Pedestrian Density (persons / m^2)
    2. Flow Rate (persons / second crossing bottleneck line)
    """
    x_min, x_max = corridor_x_range
    y_min, y_max = corridor_y_range
    corridor_area = (x_max - x_min) * (y_max - y_min) # 2.4 m^2

    frames = sorted(set(df_pred["frame"].unique()).intersection(set(df_gt["frame"].unique())))
    frame_step = int(max(1, round(fps * window_sec)))

    # 1. Density Calculation (persons / m^2)
    gt_in = df_gt[
        (df_gt["x"] >= x_min) & (df_gt["x"] <= x_max) &
        (df_gt["y"] >= y_min) & (df_gt["y"] <= y_max)
    ]
    pred_in = df_pred[
        (df_pred["x"] >= x_min) & (df_pred["x"] <= x_max) &
        (df_pred["y"] >= y_min) & (df_pred["y"] <= y_max)
    ]

    density_gt_series = gt_in.groupby("frame")["id"].nunique() / corridor_area
    density_pred_series = pred_in.groupby("frame")["track_id"].nunique() / corridor_area

    # Align series across common frames
    aligned_density = pd.DataFrame({
        "frame": frames,
        "density_gt": [density_gt_series.get(f, 0.0) for f in frames],
        "density_pred": [density_pred_series.get(f, 0.0) for f in frames],
    })

    # 2. Flow Rate (passages across bottleneck line per second)
    def count_crossings(df_traj: pd.DataFrame, id_col: str) -> List[int]:
        crossings = []
        for _, group in df_traj.groupby(id_col):
            group = group.sort_values("frame")
            xs = group["x"].values
            fs = group["frame"].values
            for k in range(len(xs) - 1):
                if xs[k] < bottleneck_line_x <= xs[k + 1]:
                    crossings.append(fs[k + 1])
        return crossings

    gt_crossings = count_crossings(df_gt[df_gt["frame"].isin(frames)], "id")
    pred_crossings = count_crossings(df_pred[df_pred["frame"].isin(frames)], "track_id")

    # Time series of flow rate in sliding windows
    time_bins = np.arange(frames[0], frames[-1] + frame_step, frame_step)
    flow_gt = []
    flow_pred = []
    timestamps_sec = []

    for idx in range(len(time_bins) - 1):
        f_start = time_bins[idx]
        f_end = time_bins[idx + 1]
        t_sec = (f_start - frames[0]) / fps
        timestamps_sec.append(t_sec)

        c_gt = sum(f_start <= cf < f_end for cf in gt_crossings) / window_sec
        c_pred = sum(f_start <= cf < f_end for cf in pred_crossings) / window_sec

        flow_gt.append(c_gt)
        flow_pred.append(c_pred)

    df_flow = pd.DataFrame({
        "time_sec": timestamps_sec,
        "flow_gt": flow_gt,
        "flow_pred": flow_pred,
    })

    # Physics summary statistics
    mean_dens_gt = float(aligned_density["density_gt"].mean())
    mean_dens_pred = float(aligned_density["density_pred"].mean())
    density_mae = float(np.mean(np.abs(aligned_density["density_gt"] - aligned_density["density_pred"])))

    mean_flow_gt = float(np.mean(flow_gt)) if flow_gt else 0.0
    mean_flow_pred = float(np.mean(flow_pred)) if flow_pred else 0.0
    flow_mae = float(np.mean(np.abs(np.array(flow_gt) - np.array(flow_pred)))) if flow_gt else 0.0

    return {
        "corridor_area_m2": corridor_area,
        "mean_density_gt": round(mean_dens_gt, 2),
        "mean_density_pred": round(mean_dens_pred, 2),
        "density_mae": round(density_mae, 2),
        "mean_flow_gt": round(mean_flow_gt, 2),
        "mean_flow_pred": round(mean_flow_pred, 2),
        "flow_mae": round(flow_mae, 2),
        "density_df": aligned_density,
        "flow_df": df_flow,
    }


def log_experiment_results(
    records: Dict[str, Any],
    csv_path: str = "results/experiment_logs.csv",
) -> pd.DataFrame:
    """
    Appends or creates experimental logs CSV.
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df_new = pd.DataFrame([records])

    if os.path.exists(csv_path):
        df_existing = pd.read_csv(csv_path)
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_combined = df_new

    df_combined.to_csv(csv_path, index=False)
    print(f"Logged experiment metrics to {csv_path}")
    return df_combined
