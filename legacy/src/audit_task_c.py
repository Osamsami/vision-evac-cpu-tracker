"""
Technical Audit Script - Task C
Analyzes spatial distribution of detections and investigates approach zone (x < 0).
"""

import os
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# 1. Inspect saved predictions_best.csv
PREDS_PATH = "results/predictions_best.csv"
df_preds = pd.read_csv(PREDS_PATH)

total_dets = len(df_preds)
app_zone = df_preds[df_preds["x"] < 0.0]
corridor_zone = df_preds[(df_preds["x"] >= 0.0) & (df_preds["x"] <= 2.0)]
exit_zone = df_preds[df_preds["x"] > 2.0]

print("=== Task C.2: Saved Detection Counts per Spatial Region ===")
print(f"Total detections: {total_dets}")
print(f"Approach zone (x < 0 m, y_px > 625 px): {len(app_zone)} ({len(app_zone)/total_dets*100:.2f}%)")
print(f"Corridor zone (0 <= x <= 2 m, 81 <= y_px <= 625 px): {len(corridor_zone)} ({len(corridor_zone)/total_dets*100:.2f}%)")
print(f"Beyond exit zone (x > 2 m, y_px < 81 px): {len(exit_zone)} ({len(exit_zone)/total_dets*100:.2f}%)")

print("\nSummary of x coordinate (m):")
print(df_preds["x"].describe())

print("\nSummary of y_px coordinate (px):")
print(df_preds["y_px"].describe())

# Check minimum x in predictions
print(f"Min predicted x: {df_preds['x'].min():.3f} m (corresponding to max y_px: {df_preds['y_px'].max():.1f} px)")
print(f"Max predicted x: {df_preds['x'].max():.3f} m (corresponding to min y_px: {df_preds['y_px'].min():.1f} px)")

