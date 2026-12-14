"""Append one row per evaluated run to results/runs.csv. Existing rows are never changed."""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS_CSV = ROOT / "results" / "runs.csv"

COLUMNS = [
    "run_id", "timestamp", "clip_id", "model", "imgsz", "conf", "preprocessing",
    "tracker_config", "cpu_fps", "latency_ms",
    "mota_pct", "motp_m", "idf1_pct", "id_switches", "false_positives", "misses", "corridor_recall_pct",
    "approach_mota_pct", "approach_idf1_pct", "approach_recall_pct", "approach_misses",
    "density_mae", "flow_mae", "predictions", "unique_tracks",
    "frames_evaluated", "frames_in_clip", "notes",
    "v2_approach_gt_obs", "v2_approach_recall_pct", "v2_approach_precision_pct", "v2_approach_f1_pct",
    "v2_approach_recall05_pct", "v2_approach_idf1_pct",
    "v2_corridor_gt_obs", "v2_corridor_recall_pct", "v2_corridor_precision_pct", "v2_corridor_f1_pct",
    "v2_corridor_recall05_pct", "v2_corridor_idf1_pct",
    "v2_density_mae", "v2_width_m", "v2_frames_without_pred",
]


def append_run(row: Dict[str, Any], path: Path = RUNS_CSV) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row)

    # Old rows are read as text, so their cells are written back exactly as they were.
    old = pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame(columns=COLUMNS)
    run_id = row.get("run_id") or f"RUN-{len(old) + 1:03d}"
    row["run_id"] = run_id
    row["timestamp"] = row.get("timestamp") or datetime.now().isoformat(timespec="seconds")

    if run_id in set(old.get("run_id", [])):
        raise ValueError(f"run_id {run_id} already exists in {path}")

    new = pd.DataFrame([row])
    combined = pd.concat([old, new], ignore_index=True)
    extra = [c for c in combined.columns if c not in COLUMNS]
    combined = combined[[c for c in COLUMNS if c in combined.columns] + extra]
    combined.to_csv(path, index=False)
    return run_id
