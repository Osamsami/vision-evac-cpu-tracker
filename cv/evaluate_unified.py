"""Single 0.50 m evaluator for VisionEvac position detections and trajectories.

Detection scores use maximum-cardinality, minimum-distance assignment per
source frame. CLEAR MOT uses motmetrics' identity-aware association with the
same distance gate. Every frame in the specified inclusive interval counts.
The approach rectangle is shared by the experiment; flow is measured through
the neck at x=1 m, using consecutive-frame crossings only.

All outputs are new files below data/processed/cv/verified_dec20.
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import motmetrics as mm
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/cv/verified_dec20"
MATCH_DISTANCE_M = 0.50
APPROACH = (-6.39, -1e-9, -3.36, 2.88)
EXIT_X = 1.0
METHODS = ("full640", "tiles3", "hats")
SPLITS = {
    "4D010_w120_l200_h0": "train",
    "4D020_w120_l200_h1": "validation",
    "4D030_w080_l200_h0": "test",
}


def load_ground_truth(path, frame_start=None, frame_end=None):
    """Read PeTrack text or a previously extracted reference CSV."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        table = pd.read_csv(path)
    else:
        table = pd.read_csv(path, sep=r"\s+", comment="#",
                            names=["id", "frame", "x", "y", "z", "markerID"])
    if frame_start is not None:
        table = table.loc[table.frame >= frame_start]
    if frame_end is not None:
        table = table.loc[table.frame <= frame_end]
    return table


def in_box(table, box):
    x0, x1, y0, y1 = box
    return table.loc[table.x.between(x0, x1) & table.y.between(y0, y1)]


def _normalise(table, id_column, frames):
    required = ["frame", id_column, "x", "y"]
    if not set(required).issubset(table.columns):
        raise ValueError(f"Missing required columns: {set(required) - set(table.columns)}")
    table = table.loc[:, required].copy()
    for col in required:
        table[col] = pd.to_numeric(table[col], errors="raise")
    if not np.isfinite(table.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite trajectory values")
    if not (table.frame == table.frame.astype(int)).all():
        raise ValueError("Frame indices must be integers")
    if not (table[id_column] == table[id_column].astype(int)).all():
        raise ValueError("Track IDs must be integers")
    table["frame"] = table.frame.astype(int)
    table[id_column] = table[id_column].astype(int)
    table = table.loc[table.frame.isin(frames)]
    if table.duplicated(["frame", id_column]).any():
        raise ValueError("Duplicate identity within a frame")
    return table


def _groups(table, id_column):
    return {int(f): (group[id_column].tolist(), group[["x", "y"]].to_numpy())
            for f, group in table.groupby("frame", sort=False)}


def _ratio(num, den):
    return float(num / den) if den else None


def _finite(value):
    return float(value) if math.isfinite(value) else None


def _position_metrics(gt, pred, frames, box, *, include_mot=True):
    gt_groups = _groups(in_box(gt, box), "id")
    pred_groups = _groups(in_box(pred, box), "track_id")
    empty = ([], np.empty((0, 2)))
    acc = mm.MOTAccumulator(auto_id=False) if include_mot else None
    n_gt = n_pred = hits = 0
    distance_sum = 0.0
    for frame in frames:
        gt_ids, a = gt_groups.get(frame, empty)
        pred_ids, b = pred_groups.get(frame, empty)
        n_gt += len(a)
        n_pred += len(b)
        distance = cdist(a, b)
        valid = distance <= MATCH_DISTANCE_M
        if distance.size:
            # The penalty exceeds the sum of all possible valid costs.
            # Consequently a valid extra match always beats a shorter partial assignment.
            penalty = (min(distance.shape) + 1) * (MATCH_DISTANCE_M + 1)
            rows, cols = linear_sum_assignment(np.where(valid, distance, penalty))
            matched = valid[rows, cols]
            hits += int(matched.sum())
            distance_sum += float(distance[rows[matched], cols[matched]].sum())
        if acc is not None:
            acc.update(gt_ids, pred_ids, np.where(valid, distance, np.nan), frameid=int(frame))
    scores = {
        "gt_observations": n_gt, "pred_observations": n_pred, "detection_matches": hits,
        "recall": _ratio(hits, n_gt), "precision": _ratio(hits, n_pred),
        "f1": _ratio(2 * hits, n_gt + n_pred),
        "mean_detection_error_m": _ratio(distance_sum, hits),
        "frames_without_predictions": sum(not len(pred_groups.get(f, empty)[0]) for f in frames),
    }
    if acc is None:
        return scores, None
    summary = mm.metrics.create().compute(
        acc, metrics=["num_frames", "num_matches", "num_detections", "num_false_positives",
                      "num_misses", "num_switches", "num_fragmentations", "mota", "motp",
                      "idf1", "idp", "idr"], name="approach")
    row = summary.iloc[0]
    if int(row.num_frames) != len(frames):
        raise AssertionError("MOT accumulator did not count every source frame")
    scores.update(
        mota=_finite(row.mota), motp_m=_finite(row.motp), idf1=_finite(row.idf1),
        idp=_finite(row.idp), idr=_finite(row.idr),
        mot_matches=int(row.num_detections), mot_false_positives=int(row.num_false_positives),
        mot_misses=int(row.num_misses), id_switches=int(row.num_switches),
        fragmentations=int(row.num_fragmentations),
    )
    return scores, summary


def detection_scores(gt, pred, frames, box, max_dist=MATCH_DISTANCE_M):
    """Compatibility adapter for the historical W input export; fixed gate only."""
    if max_dist != MATCH_DISTANCE_M:
        raise ValueError("VisionEvac uses one matching distance: 0.50 m")
    frames = list(frames)
    scores, _ = _position_metrics(_normalise(gt, "id", frames),
                                  _normalise(pred, "track_id", frames), frames, box,
                                  include_mot=False)
    return {"gt_obs": scores["gt_observations"], "pred_obs": scores["pred_observations"],
            "hits": scores["detection_matches"],
            **{f"{k}_pct": None if scores[k] is None else round(100 * scores[k], 2)
               for k in ("recall", "precision", "f1")},
            "mean_error_m": scores["mean_detection_error_m"]}


def crossing_frames(table, id_column, width_m, exit_x=EXIT_X):
    """First forward crossing per ID; require adjacent source frames.

    Interpolate the crossing position and time. Missing-track gaps are not
    silently filled; stride-based pipelines must export interpolated trajectories.
    """
    ordered = table.sort_values([id_column, "frame"])
    previous = ordered.groupby(id_column, sort=False)[["frame", "x", "y"]].shift()
    mask = ((ordered.frame - previous.frame == 1) &
            (previous.x < exit_x) & (ordered.x >= exit_x))
    rows = ordered.loc[mask]
    prev = previous.loc[mask]
    fraction = (exit_x - prev.x) / (rows.x - prev.x)
    cross_y = prev.y + fraction * (rows.y - prev.y)
    valid = cross_y.abs() <= width_m / 2
    times = (prev.frame + fraction).loc[valid]
    return pd.DataFrame({"id": rows.loc[valid, id_column], "frame": times}).drop_duplicates("id").frame.to_numpy()


def physics_metrics(gt, pred, frames, box, width_m, fps, exit_x=EXIT_X):
    """Approach occupancy error and independent neck density/flow errors."""
    x0, x1, y0, y1 = box
    area = (x1 - x0) * (y1 - y0)
    neck = (0.0, 2.0, -width_m / 2, width_m / 2)

    def counts(table, rid, region):
        return in_box(table, region).groupby("frame")[rid].nunique().reindex(frames, fill_value=0).to_numpy()

    a, b = counts(gt, "id", box), counts(pred, "track_id", box)
    c, d = counts(gt, "id", neck), counts(pred, "track_id", neck)
    gt_cross, pred_cross = crossing_frames(gt, "id", width_m, exit_x), crossing_frames(pred, "track_id", width_m, exit_x)
    start, end = frames[0], frames[-1] + 1
    # One-second bins; the final bin may be shorter.
    edges = np.append(np.arange(start, end, fps, dtype=float), end)
    duration = np.diff(edges) / fps
    gf = np.histogram(gt_cross, bins=edges)[0] / duration
    pf = np.histogram(pred_cross, bins=edges)[0] / duration
    seconds = len(frames) / fps
    return {
        "approach_area_m2": area, "gt_mean_approach": float(a.mean()), "pred_mean_approach": float(b.mean()),
        "queue_mae_people": float(np.abs(a - b).mean()),
        "approach_density_mae_p_m2": float(np.abs(a - b).mean() / area),
        "neck_density_mae_p_m2": float(np.abs(c - d).mean() / (2.0 * width_m)),
        "gt_exits": int(len(gt_cross)), "pred_exits": int(len(pred_cross)),
        "gt_flow_p_s": float(len(gt_cross) / seconds), "pred_flow_p_s": float(len(pred_cross) / seconds),
        "flow_mae_p_s": float(np.average(np.abs(gf - pf), weights=duration)),
    }


def evaluate_trajectories(gt, pred, *, start_frame, end_frame, approach_box, width_m,
                          fps, split, clip_id, method, recording=""):
    """Evaluate one complete inclusive frame interval in metric coordinates."""
    if not isinstance(start_frame, (int, np.integer)) or not isinstance(end_frame, (int, np.integer)):
        raise ValueError("Frame interval must be integers")
    if start_frame > end_frame or fps <= 0 or width_m <= 0:
        raise ValueError("Invalid frame interval, FPS or width")
    if not (approach_box[0] < approach_box[1] and approach_box[2] < approach_box[3]):
        raise ValueError("Invalid approach rectangle")
    frames = list(range(int(start_frame), int(end_frame) + 1))
    gt = _normalise(gt, "id", frames)
    pred = _normalise(pred, "track_id", frames)
    scores, _ = _position_metrics(gt, pred, frames, approach_box)
    physics = physics_metrics(gt, pred, frames, approach_box, width_m, fps)
    return {"clip_id": clip_id, "recording": recording, "split": split, "method": method,
            "start_frame": start_frame, "end_frame": end_frame, "frames_evaluated": len(frames),
            "fps": fps, "width_m": width_m, "match_distance_m": MATCH_DISTANCE_M,
            "approach_x_min_m": approach_box[0], "approach_x_max_m": approach_box[1],
            "approach_y_min_m": approach_box[2], "approach_y_max_m": approach_box[3],
            **scores, **physics}


def baseline_rows():
    manifests = [(ROOT / "data/clips/legacy/clips_manifest.csv", ROOT / "data/processed/cv/legacy/cv"),
                 (ROOT / "data/clips/clips_manifest.csv", ROOT / "data/processed/cv/windows")]
    for manifest, folder in manifests:
        for clip in pd.read_csv(manifest).itertuples():
            stem = Path(clip.video).stem
            width = float(re.search(r"_w(\d+)_", stem).group(1)) / 100
            reference = ROOT / "data/raw/juelich_2021/trajectories" / f"{stem}.txt"
            gt = load_ground_truth(reference, clip.start_frame, clip.end_frame)
            for method in METHODS:
                path = folder / f"{method}_{clip.clip_id}.csv"
                pred = pd.read_csv(path)
                row = evaluate_trajectories(gt, pred, start_frame=clip.start_frame,
                                           end_frame=clip.end_frame, approach_box=APPROACH,
                                           width_m=width, fps=clip.fps, split=SPLITS[stem],
                                           clip_id=clip.clip_id, recording=stem, method=method)
                row.update(window_set=clip.clip_id[0], predictions_path=path.relative_to(ROOT).as_posix(),
                           reference_path=reference.relative_to(ROOT).as_posix(),
                           mapping="historical_all_three_recordings")
                print(f"{clip.clip_id} {method}: recall={row['recall']} IDF1={row['idf1']}", flush=True)
                yield row


def write_new(table, path):
    path = Path(path).resolve()
    if not path.is_relative_to(OUT.resolve()):
        raise ValueError(f"Output must be located under {OUT}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as file:
        table.to_csv(file, index=False)
    print(path, flush=True)


def summarise_baseline(table):
    # C and W overlap and are not independent; never pool them as independent recordings.
    columns = ["recall", "precision", "f1", "mota", "motp_m", "idf1", "id_switches",
               "queue_mae_people", "approach_density_mae_p_m2", "neck_density_mae_p_m2", "flow_mae_p_s"]
    rows = []
    for (window_set, method), group in table.groupby(["window_set", "method"]):
        row = {"window_set": window_set, "method": method, "n_clips": len(group),
               "n_recordings": group.recording.nunique()}
        for col in columns:
            row[f"{col}_clip_mean"] = group[col].mean()
            row[f"{col}_clip_sd"] = group[col].std(ddof=1)
            row[f"{col}_defined_clips"] = int(group[col].notna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--pred", type=Path)
    parser.add_argument("--gt", type=Path)
    parser.add_argument("--frames", type=int, nargs=2, metavar=("START", "END"))
    parser.add_argument("--approach", type=float, nargs=4, default=APPROACH)
    parser.add_argument("--width", type=float)
    parser.add_argument("--fps", type=float, default=25)
    parser.add_argument("--split", choices=["train", "validation", "test", "historical"])
    parser.add_argument("--clip")
    parser.add_argument("--recording", default="")
    parser.add_argument("--method")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args(argv)
    if args.baseline:
        table = pd.DataFrame(baseline_rows())
        if len(table) != 30 or table.duplicated(["clip_id", "method"]).any():
            raise ValueError("Expected 30 distinct baseline combinations")
        write_new(table, args.output)
        if args.summary:
            write_new(summarise_baseline(table), args.summary)
    else:
        if not all((args.pred, args.gt, args.frames, args.width, args.split, args.clip, args.method)):
            parser.error("Custom evaluation requires --pred --gt --frames --width --split --clip --method")
        result = evaluate_trajectories(load_ground_truth(args.gt), pd.read_csv(args.pred),
                                      start_frame=args.frames[0], end_frame=args.frames[1],
                                      approach_box=args.approach, width_m=args.width, fps=args.fps,
                                      split=args.split, clip_id=args.clip, recording=args.recording, method=args.method)
        result["predictions_path"] = str(args.pred)
        result["reference_path"] = str(args.gt)
        write_new(pd.DataFrame([result]), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
