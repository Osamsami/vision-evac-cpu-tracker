"""
Technical Audit Script - Task B
Measures diagnostic statistics across the 4 grid configurations on frames 350-409.
Saves results/audit/nano_diagnosis.csv.
"""

import os
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from ultralytics.utils.ops import xyxy2xywh

VIDEO_PATH = "Data/juelich_2021/videos/4D010_w120_l200_h0.mp4"
START_FRAME = 350
NUM_FRAMES = 60

# Load frames
cap = cv2.VideoCapture(VIDEO_PATH)
cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
frames = [cap.read()[1] for _ in range(NUM_FRAMES)]
cap.release()

configs = [
    {"name": "nano-416", "model": "yolov8n.pt", "imgsz": 416, "conf": 0.08},
    {"name": "nano-640", "model": "yolov8n.pt", "imgsz": 640, "conf": 0.08},
    {"name": "small-416", "model": "yolov8s.pt", "imgsz": 416, "conf": 0.08},
    {"name": "small-640", "model": "yolov8s.pt", "imgsz": 640, "conf": 0.08},
    {"name": "nano-416-conf0.05", "model": "yolov8n.pt", "imgsz": 416, "conf": 0.05},
]

results_summary = []
all_detections_by_run = {}

for cfg in configs:
    run_name = cfg["name"]
    model_file = cfg["model"]
    imgsz = cfg["imgsz"]
    conf = cfg["conf"]

    model = YOLO(model_file)
    # Warmup
    _ = model.track(frames[0], tracker="bytetrack.yaml", persist=True, imgsz=imgsz, device="cpu", conf=conf, classes=[0], verbose=False)

    run_detections = []
    frame_det_counts = []
    unique_tracks = set()

    for idx, f in enumerate(frames):
        res = model.track(f, tracker="bytetrack.yaml", persist=True, imgsz=imgsz, device="cpu", conf=conf, classes=[0], verbose=False)
        boxes = res[0].boxes
        n_det = len(boxes) if boxes is not None else 0
        frame_det_counts.append(n_det)

        if boxes is not None and n_det > 0:
            confs = boxes.conf.cpu().numpy()
            xyxy = boxes.xyxy.cpu().numpy()
            tids = boxes.id.int().cpu().numpy() if boxes.id is not None else []
            if len(tids) > 0:
                unique_tracks.update(tids.tolist())

            orig_w = xyxy[:, 2] - xyxy[:, 0]
            orig_h = xyxy[:, 3] - xyxy[:, 1]

            # Scale to input size: original is 4000x3000 (aspect ratio 4:3)
            # In YOLO letterboxing, 4000x3000 scaled to imgsz: scale factor = imgsz / 4000
            scale = imgsz / 4000.0
            resized_w = orig_w * scale
            resized_h = orig_h * scale

            for i in range(n_det):
                run_detections.append({
                    "run": run_name,
                    "frame_idx": START_FRAME + idx,
                    "rel_frame": idx,
                    "conf": float(confs[i]),
                    "track_id": int(tids[i]) if len(tids) > 0 else -1,
                    "orig_w": float(orig_w[i]),
                    "orig_h": float(orig_h[i]),
                    "resized_w": float(resized_w[i]),
                    "resized_h": float(resized_h[i]),
                    "x1": float(xyxy[i, 0]),
                    "y1": float(xyxy[i, 1]),
                    "x2": float(xyxy[i, 2]),
                    "y2": float(xyxy[i, 3]),
                })

    all_detections_by_run[run_name] = run_detections

    # Compute summary statistics
    all_confs = [d["conf"] for d in run_detections]
    all_orig_w = [d["orig_w"] for d in run_detections]
    all_orig_h = [d["orig_h"] for d in run_detections]
    all_res_w = [d["resized_w"] for d in run_detections]
    all_res_h = [d["resized_h"] for d in run_detections]

    n_below_low = sum(c < 0.10 for c in all_confs)
    n_between_low_high = sum(0.10 <= c < 0.25 for c in all_confs)
    n_above_high = sum(c >= 0.25 for c in all_confs)

    results_summary.append({
        "Configuration": run_name,
        "Model": model_file,
        "Input Size": imgsz,
        "Detector Conf": conf,
        "Total Frames": NUM_FRAMES,
        "Frames with >=1 Det": sum(c > 0 for c in frame_det_counts),
        "Total Detections": len(run_detections),
        "Unique Tracks": len(unique_tracks),
        "Mean Detections/Frame": round(float(np.mean(frame_det_counts)), 2),
        "Max Detections/Frame": int(np.max(frame_det_counts)),
        "Conf Min": round(float(np.min(all_confs)), 4) if all_confs else 0.0,
        "Conf Median": round(float(np.median(all_confs)), 4) if all_confs else 0.0,
        "Conf Max": round(float(np.max(all_confs)), 4) if all_confs else 0.0,
        "Detections Conf < 0.10": n_below_low,
        "Detections 0.10 <= Conf < 0.25": n_between_low_high,
        "Detections Conf >= 0.25 (new_track_thresh)": n_above_high,
        "Median Orig BBox Width (px)": round(float(np.median(all_orig_w)), 1) if all_orig_w else 0.0,
        "Median Orig BBox Height (px)": round(float(np.median(all_orig_h)), 1) if all_orig_h else 0.0,
        "Median Resized Width (px)": round(float(np.median(all_res_w)), 1) if all_res_w else 0.0,
        "Median Resized Height (px)": round(float(np.median(all_res_h)), 1) if all_res_h else 0.0,
    })

df_diag = pd.DataFrame(results_summary)
os.makedirs("results/audit", exist_ok=True)
df_diag.to_csv("results/audit/nano_diagnosis.csv", index=False)
print("Saved diagnosis summary to results/audit/nano_diagnosis.csv")
print(df_diag.to_string())

