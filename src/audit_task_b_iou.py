"""
Technical Audit Script - Task B.4
Calculates consecutive frame presence and inter-frame IoU for all detections in nano-416.
"""

import pandas as pd
import numpy as np


def compute_iou(boxA, boxB):
    # box: [x1, y1, x2, y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = interArea / float(boxAArea + boxBArea - interArea) if (boxAArea + boxBArea - interArea) > 0 else 0.0
    return iou


def analyze_consecutive_detections(detections_list):
    # Group detections by relative frame index
    frames_dict = {}
    for d in detections_list:
        rf = d["rel_frame"]
        frames_dict.setdefault(rf, []).append(d)

    consecutive_analysis = []
    for d in detections_list:
        rf = d["rel_frame"]
        box = [d["x1"], d["y1"], d["x2"], d["y2"]]

        # Check if previous frame has detections
        has_prev_frame = (rf - 1) in frames_dict
        prev_boxes = frames_dict.get(rf - 1, [])
        max_iou_prev = max([compute_iou(box, [pb["x1"], pb["y1"], pb["x2"], pb["y2"]]) for pb in prev_boxes], default=0.0)

        # Check if next frame has detections
        has_next_frame = (rf + 1) in frames_dict
        next_boxes = frames_dict.get(rf + 1, [])
        max_iou_next = max([compute_iou(box, [nb["x1"], nb["y1"], nb["x2"], nb["y2"]]) for nb in next_boxes], default=0.0)

        consecutive_analysis.append({
            "frame_idx": d["frame_idx"],
            "rel_frame": rf,
            "conf": d["conf"],
            "has_det_prev_frame": has_prev_frame,
            "max_iou_prev": round(max_iou_prev, 4),
            "iou_prev_ge_match_thresh_0_8": max_iou_prev >= 0.8,
            "has_det_next_frame": has_next_frame,
            "max_iou_next": round(max_iou_next, 4),
            "iou_next_ge_match_thresh_0_8": max_iou_next >= 0.8,
            "conf_ge_new_track_thresh_0_25": d["conf"] >= 0.25,
            "conf_ge_track_high_thresh_0_25": d["conf"] >= 0.25,
            "conf_ge_track_low_thresh_0_10": d["conf"] >= 0.10,
        })

    return pd.DataFrame(consecutive_analysis)

