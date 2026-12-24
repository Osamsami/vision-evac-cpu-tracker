"""
Audit Task D: Full Evaluation of YOLOv8-small @ 416 vs YOLOv8-small @ 640.
Uses the identical evaluation window (frames 300-549) and ground truth.
Saves new predictions to results/audit/small_416_predictions.csv without modifying existing files.
"""

import os
import sys
sys.path.append(os.path.abspath("."))
import pandas as pd
import numpy as np
from src.tracker import run_tracking_pipeline
from src.evaluation import load_ground_truth, compute_mot_metrics, compute_crowd_physics_metrics

VIDEO_PATH = "Data/juelich_2021/videos/4D010_w120_l200_h0.mp4"
GT_PATH = "Data/juelich_2021/trajectories/4D010_w120_l200_h0.txt"
START_FRAME = 300
NUM_FRAMES = 250
CONF_THRESH = 0.08

OUT_CSV_416 = "results/audit/small_416_predictions.csv"
OUT_VIDEO_416 = "results/audit/small_416_annotated.mp4"

print("=== Running Tracking for YOLOv8-small @ 416 (CPU) on frames 300-549 ===")
df_preds_416 = run_tracking_pipeline(
    video_path=VIDEO_PATH,
    model_name="yolov8s.pt",
    imgsz=416,
    start_frame=START_FRAME,
    num_frames=NUM_FRAMES,
    conf_thresh=CONF_THRESH,
    output_video_path=OUT_VIDEO_416,
    output_csv_path=OUT_CSV_416
)

print(f"Generated {len(df_preds_416)} detections for small-416.")

# Load GT
df_gt = load_ground_truth(GT_PATH, frame_start=START_FRAME, frame_end=START_FRAME + NUM_FRAMES - 1)

# Evaluate small-416
mot_416, summary_416 = compute_mot_metrics(
    df_gt=df_gt,
    df_pred=df_preds_416,
    max_distance_m=1.0,
    corridor_x_min=-0.5,
    corridor_x_max=2.2
)

phys_416 = compute_crowd_physics_metrics(
    df_gt=df_gt,
    df_pred=df_preds_416,
    corridor_x_range=(0.0, 2.0),
    corridor_y_range=(-0.6, 0.6),
    bottleneck_line_x=1.0,
    fps=25.0,
    window_sec=1.0
)

# Load existing EXP-01 (small-640) from experiment_logs.csv
df_logs = pd.read_csv("results/experiment_logs.csv")
exp_640 = df_logs.iloc[0].to_dict()

# Grid row for small-416 speed
df_grid = pd.read_csv("results/model_comparison_grid.csv")
grid_416 = df_grid[(df_grid["Model"] == "YOLOv8-small") & (df_grid["Input Size"] == 416)].iloc[0]

comparison = [
    {
        "Metric": "Model Architecture",
        "YOLOv8-small @ 416": "YOLOv8-small",
        "YOLOv8-small @ 640 (EXP-01)": "YOLOv8-small",
    },
    {
        "Metric": "Input Resolution",
        "YOLOv8-small @ 416": "416x416",
        "YOLOv8-small @ 640 (EXP-01)": "640x640",
    },
    {
        "Metric": "Execution Device",
        "YOLOv8-small @ 416": "CPU",
        "YOLOv8-small @ 640 (EXP-01)": "CPU",
    },
    {
        "Metric": "CPU FPS",
        "YOLOv8-small @ 416": float(grid_416["CPU FPS"]),
        "YOLOv8-small @ 640 (EXP-01)": float(exp_640["CPU_FPS"]),
    },
    {
        "Metric": "Inference Time (ms)",
        "YOLOv8-small @ 416": float(grid_416["Inference Time (ms)"]),
        "YOLOv8-small @ 640 (EXP-01)": float(exp_640["Inference_Time_ms"]),
    },
    {
        "Metric": "Evaluation Frames",
        "YOLOv8-small @ 416": f"{START_FRAME} - {START_FRAME + NUM_FRAMES - 1} (250 frames)",
        "YOLOv8-small @ 640 (EXP-01)": f"{START_FRAME} - {START_FRAME + NUM_FRAMES - 1} (250 frames)",
    },
    {
        "Metric": "Total Predictions",
        "YOLOv8-small @ 416": len(df_preds_416),
        "YOLOv8-small @ 640 (EXP-01)": 990,
    },
    {
        "Metric": "Unique Track IDs",
        "YOLOv8-small @ 416": df_preds_416["track_id"].nunique(),
        "YOLOv8-small @ 640 (EXP-01)": pd.read_csv("results/predictions_best.csv")["track_id"].nunique(),
    },
    {
        "Metric": "MOTA (%)",
        "YOLOv8-small @ 416": mot_416["MOTA (%)"],
        "YOLOv8-small @ 640 (EXP-01)": exp_640["MOTA_pct"],
    },
    {
        "Metric": "MOTP (m)",
        "YOLOv8-small @ 416": mot_416["MOTP (m)"],
        "YOLOv8-small @ 640 (EXP-01)": exp_640["MOTP_m"],
    },
    {
        "Metric": "IDF1 (%)",
        "YOLOv8-small @ 416": mot_416["IDF1 (%)"],
        "YOLOv8-small @ 640 (EXP-01)": exp_640["IDF1_pct"],
    },
    {
        "Metric": "ID Switches",
        "YOLOv8-small @ 416": mot_416["ID Switches"],
        "YOLOv8-small @ 640 (EXP-01)": int(exp_640["ID_Switches"]),
    },
    {
        "Metric": "False Positives",
        "YOLOv8-small @ 416": mot_416["False Positives"],
        "YOLOv8-small @ 640 (EXP-01)": int(exp_640["False_Positives"]),
    },
    {
        "Metric": "Misses",
        "YOLOv8-small @ 416": mot_416["Misses"],
        "YOLOv8-small @ 640 (EXP-01)": int(exp_640["Misses"]),
    },
    {
        "Metric": "Mean GT Density (peds/m^2)",
        "YOLOv8-small @ 416": phys_416["mean_density_gt"],
        "YOLOv8-small @ 640 (EXP-01)": exp_640["Mean_Density_GT_peds_m2"],
    },
    {
        "Metric": "Mean Pred Density (peds/m^2)",
        "YOLOv8-small @ 416": phys_416["mean_density_pred"],
        "YOLOv8-small @ 640 (EXP-01)": exp_640["Mean_Density_Pred_peds_m2"],
    },
    {
        "Metric": "Density MAE (peds/m^2)",
        "YOLOv8-small @ 416": phys_416["density_mae"],
        "YOLOv8-small @ 640 (EXP-01)": exp_640["Density_MAE_peds_m2"],
    },
    {
        "Metric": "Mean GT Flow Rate (peds/s)",
        "YOLOv8-small @ 416": phys_416["mean_flow_gt"],
        "YOLOv8-small @ 640 (EXP-01)": exp_640["Mean_Flow_GT_peds_s"],
    },
    {
        "Metric": "Mean Pred Flow Rate (peds/s)",
        "YOLOv8-small @ 416": phys_416["mean_flow_pred"],
        "YOLOv8-small @ 640 (EXP-01)": exp_640["Mean_Flow_Pred_peds_s"],
    },
    {
        "Metric": "Flow Rate MAE (peds/s)",
        "YOLOv8-small @ 416": phys_416["flow_mae"],
        "YOLOv8-small @ 640 (EXP-01)": exp_640["Flow_MAE_peds_s"],
    },
]

df_comp = pd.DataFrame(comparison)
df_comp.to_csv("results/audit/small_416_vs_640_comparison.csv", index=False)
print("=== Side-by-Side Comparison Table ===")
print(df_comp.to_string(index=False))

