"""
Pedestrian Tracking Module.
Executes ByteTrack with YOLOv8 strictly on CPU.
"""

import os
import time
import cv2
import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from ultralytics import YOLO
import imageio

# Ensure PyTorch operations strictly use CPU
DEVICE = "cpu"
torch.set_default_device("cpu")

# Calibration Constants: Jülich 2021 Overhead Setup (GoPro Hero 7)
SCALE_PX_PER_METER = 272.0
ORIGIN_X_PX = 2035.0  # Centerline x in image pixel coordinates
ORIGIN_Y_PX = 625.0   # Entrance line (x_m = 0.0) in image pixel coordinates


def pixel_to_world(x_px: float, y_px: float) -> Tuple[float, float]:
    """
    Transforms image pixel coordinates (x_px, y_px) to Jülich world coordinates (x_m, y_m).
    Corridor runs along y in image (decreasing y is forward movement towards exit x_m > 0).
    Corridor width is along x in image (centered at ORIGIN_X_PX).
    """
    x_m = (ORIGIN_Y_PX - y_px) / SCALE_PX_PER_METER
    y_m = (ORIGIN_X_PX - x_px) / SCALE_PX_PER_METER
    return float(x_m), float(y_m)


def world_to_pixel(x_m: float, y_m: float) -> Tuple[float, float]:
    """
    Transforms Jülich world coordinates (x_m, y_m) to image pixel coordinates (x_px, y_px).
    """
    y_px = ORIGIN_Y_PX - (x_m * SCALE_PX_PER_METER)
    x_px = ORIGIN_X_PX - (y_m * SCALE_PX_PER_METER)
    return float(x_px), float(y_px)


def run_benchmark_grid(
    video_path: str,
    start_frame: int = 350,
    num_frames: int = 60,
    conf_thresh: float = 0.08,
) -> pd.DataFrame:
    """
    Runs the 4-way comparison grid:
    (YOLOv8-nano vs YOLOv8-small) x (640 vs 416)
    Measures CPU FPS, Inference Time (ms), Total Detections, Unique Tracks, and Track Continuity.
    """
    configs = [
        {"model_name": "data/weights/yolov8n.pt", "model_label": "YOLOv8-nano", "imgsz": 416},
        {"model_name": "data/weights/yolov8n.pt", "model_label": "YOLOv8-nano", "imgsz": 640},
        {"model_name": "data/weights/yolov8s.pt", "model_label": "YOLOv8-small", "imgsz": 416},
        {"model_name": "data/weights/yolov8s.pt", "model_label": "YOLOv8-small", "imgsz": 640},
    ]

    # Pre-load evaluation frames
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    for _ in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        raise ValueError(f"Could not read frames from {video_path} starting at {start_frame}")

    results = []

    for cfg in configs:
        model_file = cfg["model_name"]
        model_label = cfg["model_label"]
        imgsz = cfg["imgsz"]
        print(f"--- Benchmarking {model_label} @ {imgsz}x{imgsz} (CPU) ---")

        model = YOLO(model_file)

        # Warmup pass
        _ = model.track(
            frames[0],
            tracker="bytetrack.yaml",
            persist=True,
            imgsz=imgsz,
            device=DEVICE,
            conf=conf_thresh,
            classes=[0],
            verbose=False,
        )

        track_lengths: Dict[int, int] = {}
        total_detections = 0
        total_inference_time = 0.0

        t_start = time.perf_counter()
        for f in frames:
            t0 = time.perf_counter()
            res = model.track(
                f,
                tracker="bytetrack.yaml",
                persist=True,
                imgsz=imgsz,
                device=DEVICE,
                conf=conf_thresh,
                classes=[0],
                verbose=False,
            )
            t_inf = time.perf_counter() - t0
            total_inference_time += t_inf

            boxes = res[0].boxes
            if boxes is not None and len(boxes) > 0:
                total_detections += len(boxes)
                if boxes.id is not None:
                    ids = boxes.id.int().cpu().tolist()
                    for tid in ids:
                        track_lengths[tid] = track_lengths.get(tid, 0) + 1

        total_elapsed = time.perf_counter() - t_start
        fps = len(frames) / total_elapsed
        avg_inf_ms = (total_inference_time / len(frames)) * 1000.0
        unique_tracks = len(track_lengths)
        avg_track_len = (
            np.mean(list(track_lengths.values())) if track_lengths else 0.0
        )

        # Tracking consistency score: ratio of average track duration to evaluation window
        consistency_score = (avg_track_len / len(frames)) * 100.0

        results.append({
            "Model": model_label,
            "Resolution": f"{imgsz}x{imgsz}",
            "Input Size": imgsz,
            "CPU FPS": round(fps, 2),
            "Inference Time (ms)": round(avg_inf_ms, 1),
            "Total Detections": total_detections,
            "Unique Tracks": unique_tracks,
            "Avg Track Length (frames)": round(avg_track_len, 1),
            "Tracking Consistency (%)": round(consistency_score, 1),
        })

    df_results = pd.DataFrame(results)
    return df_results


def run_tracking_pipeline(
    video_path: str,
    model_name: str = "data/weights/yolov8s.pt",
    imgsz: int = 640,
    start_frame: int = 300,
    num_frames: int = 200,
    conf_thresh: float = 0.08,
    output_video_path: Optional[str] = "data/processed/cv/legacy/annotated_output.mp4",
    output_csv_path: Optional[str] = "data/processed/cv/legacy/predictions_best.csv",
) -> pd.DataFrame:
    """
    Executes full ByteTrack pipeline on CPU, generating annotated video and trajectory CSV.
    """
    print(f"Initializing tracking pipeline: {model_name} @ {imgsz}x{imgsz} strictly on CPU")
    model = YOLO(model_name)

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 25.0

    records = []
    annotated_frames = []

    # Corridor visual boundaries in pixel space
    # Corridor length: x_m in [0.0, 2.0]
    # Corridor width: y_m in [-0.6, 0.6]
    y_entrance = int(ORIGIN_Y_PX)
    y_exit = int(ORIGIN_Y_PX - (2.0 * SCALE_PX_PER_METER))
    x_left = int(ORIGIN_X_PX - (0.6 * SCALE_PX_PER_METER))
    x_right = int(ORIGIN_X_PX + (0.6 * SCALE_PX_PER_METER))

    for frame_idx in range(start_frame, start_frame + num_frames):
        ret, frame = cap.read()
        if not ret:
            break

        # ByteTrack inference strictly on CPU
        res = model.track(
            frame,
            tracker="bytetrack.yaml",
            persist=True,
            imgsz=imgsz,
            device=DEVICE,
            conf=conf_thresh,
            classes=[0],
            verbose=False,
        )

        boxes = res[0].boxes
        annotated = frame.copy()

        # Draw corridor guidelines
        cv2.rectangle(annotated, (x_left, y_exit), (x_right, y_entrance), (0, 255, 255), 4)
        cv2.line(annotated, (x_left - 100, y_entrance), (x_right + 100, y_entrance), (0, 165, 255), 3) # Entrance (Orange)
        cv2.line(annotated, (x_left - 100, y_exit), (x_right + 100, y_exit), (0, 255, 0), 3)          # Exit (Green)
        cv2.putText(annotated, "ENTRANCE (x=0.0m)", (x_left - 100, y_entrance + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
        cv2.putText(annotated, "EXIT (x=2.0m)", (x_left - 100, y_exit - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            track_ids = (
                boxes.id.int().cpu().numpy()
                if boxes.id is not None
                else np.arange(len(boxes)) + 1
            )

            for box, conf, tid in zip(xyxy, confs, track_ids):
                bx1, by1, bx2, by2 = box
                cx_px = (bx1 + bx2) / 2.0
                cy_px = (by1 + by2) / 2.0

                # World coordinate mapping
                x_m, y_m = pixel_to_world(cx_px, cy_px)

                records.append({
                    "frame": frame_idx,
                    "track_id": int(tid),
                    "x_px": round(cx_px, 1),
                    "y_px": round(cy_px, 1),
                    "x": round(x_m, 3),
                    "y": round(y_m, 3),
                    "conf": round(float(conf), 3),
                })

                # Visual bounding box and track ID
                color = (
                    int((tid * 47) % 255),
                    int((tid * 113) % 255),
                    int((tid * 199) % 255),
                )
                cv2.rectangle(
                    annotated,
                    (int(bx1), int(by1)),
                    (int(bx2), int(by2)),
                    color,
                    3,
                )
                label = f"ID:{tid} ({x_m:.1f}m, {y_m:.1f}m)"
                cv2.putText(
                    annotated,
                    label,
                    (int(bx1), max(25, int(by1) - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )

        # Add HUD overlay
        cv2.putText(
            annotated,
            f"Frame: {frame_idx} | Device: CPU | Tracks: {len(boxes) if boxes is not None else 0}",
            (50, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            3,
        )

        # Resize for dashboard preview to ensure responsive UI streaming (e.g. 1000x750)
        preview_frame = cv2.resize(annotated, (1000, 750))
        # Convert BGR to RGB for imageio
        annotated_frames.append(cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB))

    cap.release()

    df_preds = pd.DataFrame(records)
    if output_csv_path:
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
        df_preds.to_csv(output_csv_path, index=False)
        print(f"Saved predicted trajectories ({len(df_preds)} detections) to {output_csv_path}")

    if output_video_path and annotated_frames:
        os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
        print(f"Encoding {len(annotated_frames)} frames to H.264 video at {output_video_path}...")
        imageio.mimwrite(
            output_video_path,
            annotated_frames,
            fps=fps_video,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
        )
        print(f"Video saved successfully to {output_video_path}")

    return df_preds
