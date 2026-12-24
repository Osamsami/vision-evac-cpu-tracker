"""
Audit Task C: Frame Visualization and Detection Analysis.
Saves annotated frames to results/audit/approach_zone_frames/.
"""

import os
import sys
sys.path.append(os.path.abspath("."))
import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
from src.tracker import world_to_pixel

cap = cv2.VideoCapture("Data/juelich_2021/videos/4D010_w120_l200_h0.mp4")
model = YOLO("yolov8s.pt")
df_gt = pd.read_csv("Data/juelich_2021/trajectories/4D010_w120_l200_h0.txt", sep=r"\s+", comment="#", names=["id", "frame", "x", "y", "z", "markerID"])
df_preds = pd.read_csv("results/predictions_best.csv")

os.makedirs("results/audit/approach_zone_frames", exist_ok=True)

for f_idx in [300, 400, 500]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    ret, frame = cap.read()
    if not ret:
        continue

    f_preds = df_preds[df_preds["frame"] == f_idx]
    gt_f = df_gt[df_gt["frame"] == f_idx]

    vis = frame.copy()

    # Draw approach zone line (y_px = 625, x=0.0m)
    cv2.line(vis, (0, 625), (4000, 625), (0, 165, 255), 5)
    cv2.putText(vis, "ENTRANCE LINE x=0 (y_px=625) | APPROACH ZONE BELOW (y > 625)", (100, 680), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 165, 255), 4)

    # Draw exit line (y_px = 81, x=2.0m)
    cv2.line(vis, (0, 81), (4000, 81), (0, 255, 0), 5)
    cv2.putText(vis, "EXIT LINE x=2.0m (y_px=81)", (100, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 4)

    # Draw GT positions in magenta circles
    for _, r in gt_f.iterrows():
        gx, gy = world_to_pixel(r["x"], r["y"])
        cv2.circle(vis, (int(gx), int(gy)), 14, (255, 0, 255), 3)

    # Draw YOLOv8s predictions in green
    for _, r in f_preds.iterrows():
        px, py = r["x_px"], r["y_px"]
        cv2.circle(vis, (int(px), int(py)), 22, (0, 255, 0), -1)
        cv2.putText(vis, f"ID:{int(r['track_id'])}", (int(px) - 30, int(py) - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

    # Raw YOLO detection test with conf=0.01 across full frame
    raw_res = model.predict(frame, imgsz=640, device="cpu", conf=0.01, classes=[0], verbose=False)
    raw_boxes = raw_res[0].boxes
    raw_in_app = 0
    raw_in_corr = 0
    if raw_boxes is not None and len(raw_boxes) > 0:
        for b in raw_boxes:
            by = float((b.xyxy[0][1] + b.xyxy[0][3]) / 2.0)
            if by > 625:
                raw_in_app += 1
            elif 81 <= by <= 625:
                raw_in_corr += 1

    gt_in_app = len(gt_f[gt_f["x"] < 0])
    pred_in_app = len(f_preds[f_preds["x"] < 0])
    print(f"Frame {f_idx}:")
    print(f"  Ground Truth: Total={len(gt_f)}, Approach (x<0)={gt_in_app}, Corridor={len(gt_f[(gt_f.x>=0) & (gt_f.x<=2)])}")
    print(f"  Predictions (predictions_best.csv): Total={len(f_preds)}, Approach={pred_in_app}, Corridor={len(f_preds[(f_preds.x>=0) & (f_preds.x<=2)])}")
    print(f"  Raw YOLOv8s (conf=0.01): Total={len(raw_boxes)}, Approach (y>625)={raw_in_app}, Corridor={raw_in_corr}")

    # Save visual frame to results/audit/approach_zone_frames/
    out_vis = cv2.resize(vis, (1600, 1200))
    save_path = f"results/audit/approach_zone_frames/frame_{f_idx}_audit.jpg"
    cv2.imwrite(save_path, out_vis)
    print(f"  Saved visual frame to {save_path}")

cap.release()
