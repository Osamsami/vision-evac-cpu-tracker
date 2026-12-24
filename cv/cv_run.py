"""Run a detector setup with ByteTrack on one clip and save predictions in metres (mapping v2).

Usage:
    python cv/cv_run.py --clip C01 --setup full640
    python cv/cv_run.py --clip C01 --setup tiles3
    python cv/cv_run.py --clip C01 --setup hats

full640  whole frame at 640 px, the setup of EXP-01
tiles3   3 x 3 overlapping tiles around the bottleneck, each at 640 px
hats     no neural network, finds the green hats by colour. Only works on this dataset, shown as a reference

New predictions and speed measurements go to data/processed/cv/verified_dec20/detector_runs/.
"""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision.ops import nms
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

from mapping import find_hats, pixels_to_world

ROOT = Path(__file__).resolve().parents[1]
VERIFIED_OUT = ROOT / "data" / "processed" / "cv" / "verified_dec20"
OUT_DIR = VERIFIED_OUT / "detector_runs"
VIDEO_DIR = ROOT / "data" / "raw" / "juelich_2021" / "videos"

# Pixel area around the bottleneck: x from, x to, y from, y to.
AREA = (1150, 3050, 350, 2550)
OVERLAP = 200
SETUPS = {
    "full640": {"tiles": 0, "conf": 0.08, "high": 0.25, "low": 0.1, "new": 0.25},
    "tiles3": {"tiles": 3, "conf": 0.02, "high": 0.05, "low": 0.02, "new": 0.08},
    "hats": {"tiles": 0, "conf": 1.0, "high": 0.25, "low": 0.1, "new": 0.25},
}


def tile_boxes(n: int) -> List[Tuple[int, int, int, int]]:
    if n == 0:
        return [(0, 4000, 0, 3000)]
    x0, x1, y0, y1 = AREA
    w, h = (x1 - x0 + OVERLAP * (n - 1)) / n, (y1 - y0 + OVERLAP * (n - 1)) / n
    return [(int(x0 + i * (w - OVERLAP)), int(x0 + i * (w - OVERLAP) + w),
             int(y0 + j * (h - OVERLAP)), int(y0 + j * (h - OVERLAP) + h)) for i in range(n) for j in range(n)]


def detect_people(model: YOLO, image: np.ndarray, n_tiles: int, conf: float) -> np.ndarray:
    """Rows of x1, y1, x2, y2, confidence in full image pixels. Doubles from overlapping tiles are removed."""
    found = []
    for x0, x1, y0, y1 in tile_boxes(n_tiles):
        b = model.predict(image[y0:y1, x0:x1], imgsz=640, conf=conf, classes=[0], device="cpu", verbose=False)[0].boxes
        found.append(np.column_stack([b.xyxy.numpy() + np.array([x0, y0, x0, y0]), b.conf.numpy()]))
    rows = np.vstack(found).astype(np.float32)
    if n_tiles and len(rows):
        rows = rows[nms(torch.from_numpy(rows[:, :4]), torch.from_numpy(rows[:, 4]), 0.5).numpy()]
    return rows


def detect_hats(image: np.ndarray) -> np.ndarray:
    c = find_hats(image)
    return np.column_stack([c - 45, c + 45, np.ones(len(c))]).astype(np.float32)


def run(clip_id: str, setup: str, model_file: str, *, manifest=None, out_dir=OUT_DIR) -> Path:
    out_dir = Path(out_dir).resolve()
    if not out_dir.is_relative_to(VERIFIED_OUT.resolve()):
        raise ValueError("New detector runs must stay inside verified_dec20")
    if (out_dir / f"{setup}_{clip_id}.csv").exists():
        raise FileExistsError("Choose a new output directory; existing trajectories are preserved")
    s = SETUPS[setup]
    manifest = manifest or ROOT / "data" / "clips" / "legacy" / "clips_manifest.csv"
    clip = pd.read_csv(manifest).set_index("clip_id").loc[clip_id]
    model = None if setup == "hats" else YOLO(str(ROOT / model_file))
    tracker = BYTETracker(SimpleNamespace(track_high_thresh=s["high"], track_low_thresh=s["low"],
                                          new_track_thresh=s["new"], track_buffer=30, match_thresh=0.8,
                                          fuse_score=setup != "hats"))
    cap = cv2.VideoCapture(str(VIDEO_DIR / clip["video"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(clip["start_frame"]))
    rows, seconds, n_frames = [], 0.0, 0
    for frame in range(int(clip["start_frame"]), int(clip["end_frame"]) + 1):
        ok, image = cap.read()
        if not ok:
            raise RuntimeError(f"could not read frame {frame} of {clip['video']}")
        t = time.perf_counter()
        det = detect_hats(image) if model is None else detect_people(model, image, s["tiles"], s["conf"])
        boxes = Boxes(np.column_stack([det, np.zeros(len(det), dtype=np.float32)]), image.shape[:2])
        tracks = tracker.update(boxes, image)
        seconds += time.perf_counter() - t
        n_frames += 1
        for x1, y1, x2, y2, track_id, conf, *_ in tracks:
            rows.append((frame, int(track_id), (x1 + x2) / 2, (y1 + y2) / 2, float(conf)))
    table = pd.DataFrame(rows, columns=["frame", "track_id", "x_px", "y_px", "conf"])
    table[["x", "y"]] = pixels_to_world(table[["x_px", "y_px"]].to_numpy())
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{setup}_{clip_id}.csv"
    table[["frame", "track_id", "x_px", "y_px", "x", "y", "conf"]].round(3).to_csv(out, index=False)

    ms = seconds / n_frames * 1000
    speed = out_dir / "speed.csv"
    pd.DataFrame([{"setup": setup, "clip_id": clip_id, "frames": n_frames, "latency_ms": round(ms, 1),
                   "fps": round(1000 / ms, 2)}]).to_csv(speed, mode="a", header=not speed.exists(), index=False)
    print(f"{out.name}: {len(table)} rows, {table['track_id'].nunique()} tracks, {ms:.0f} ms per frame")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clip", required=True)
    p.add_argument("--setup", choices=list(SETUPS), required=True)
    p.add_argument("--model", default="data/weights/yolov8s.pt")
    args = p.parse_args()
    run(args.clip, args.setup, args.model)


if __name__ == "__main__":
    main()
