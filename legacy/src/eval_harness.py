"""Evaluate a predictions CSV against PeTrack ground truth for one clip of clips/clips_manifest.csv.

Usage:
    python src/eval_harness.py --pred results/predictions_best.csv --clip C01
    python src/eval_harness.py --pred results/predictions_best.csv --clip C01 --acceptance
    python src/eval_harness.py --clip C01 --selftest

The numbers without a v2_ prefix are the original ones and stay unchanged. The v2_ numbers use the area
covered by ground truth, count every frame of the clip and use the real bottleneck width.
"""

import argparse
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import compute_crowd_physics_metrics, compute_mot_metrics, load_ground_truth  # noqa: E402
from run_log import append_run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "clips" / "clips_manifest.csv"
TRAJ_DIR = ROOT / "Data" / "juelich_2021" / "trajectories"
INVENTORY = ROOT / "clips" / "video_inventory.csv"

CORRIDOR_ZONE = (-0.5, 2.2)
APPROACH_ZONE = (-50.0, -1e-9)

MATCH_DIST_M = 1.0
STRICT_DIST_M = 0.5
V2_CORRIDOR_X = (0.0, 2.2)
V2_DENSITY_X = (0.0, 2.0)

V2_LOG_KEYS = [
    "v2_approach_gt_obs", "v2_approach_recall_pct", "v2_approach_precision_pct", "v2_approach_f1_pct",
    "v2_approach_recall05_pct", "v2_approach_idf1_pct",
    "v2_corridor_gt_obs", "v2_corridor_recall_pct", "v2_corridor_precision_pct", "v2_corridor_f1_pct",
    "v2_corridor_recall05_pct", "v2_corridor_idf1_pct",
    "v2_density_mae", "v2_width_m", "v2_frames_without_pred",
]

EXPECTED = {
    "predictions_best.csv": {
        "mota_pct": 4.78, "motp_m": 0.513, "idf1_pct": 28.94, "id_switches": 10,
        "false_positives": 417, "misses": 2342, "density_mae": 1.43, "flow_mae": 0.80,
    },
    "small_416_predictions.csv": {
        "mota_pct": -6.63, "motp_m": 0.449, "idf1_pct": 5.26, "id_switches": 32,
        "false_positives": 268, "misses": 2611, "density_mae": 1.92, "flow_mae": 4.50,
    },
}


def get_clip(clip_id: str, manifest_path: Path = MANIFEST) -> pd.Series:
    manifest = pd.read_csv(manifest_path)
    rows = manifest[manifest["clip_id"] == clip_id]
    if rows.empty:
        raise ValueError(f"clip {clip_id} not found in {manifest_path}")
    return rows.iloc[0]


def zone_metrics(gt: pd.DataFrame, pred: pd.DataFrame, frames: list, zone: tuple) -> Dict[str, Any]:
    lo, hi = zone
    gt_obs = int(len(gt[gt["frame"].isin(frames) & (gt["x"] >= lo) & (gt["x"] <= hi)]))
    out: Dict[str, Any] = {"gt_observations": gt_obs}
    try:
        mot, _ = compute_mot_metrics(gt, pred, corridor_x_min=lo, corridor_x_max=hi)
    except Exception as exc:
        out.update({"mota_pct": None, "motp_m": None, "idf1_pct": None, "id_switches": None,
                    "false_positives": None, "misses": None, "recall_pct": None, "error": str(exc)})
        return out
    misses = mot["Misses"]
    out.update({
        "mota_pct": mot["MOTA (%)"],
        "motp_m": mot["MOTP (m)"],
        "idf1_pct": mot["IDF1 (%)"],
        "id_switches": mot["ID Switches"],
        "false_positives": mot["False Positives"],
        "misses": misses,
        "recall_pct": round((1.0 - misses / gt_obs) * 100.0, 2) if gt_obs > 0 else None,
    })
    return out


def evaluate(predictions_csv: str, clip_id: str, manifest_path: Path = MANIFEST) -> Dict[str, Any]:
    clip = get_clip(clip_id, manifest_path)
    start, end = int(clip["start_frame"]), int(clip["end_frame"])
    fps = float(clip["fps"]) if "fps" in clip.index and pd.notna(clip["fps"]) else 25.0
    gt_path = TRAJ_DIR / f"{Path(str(clip['video'])).stem}.txt"

    gt = load_ground_truth(str(gt_path), start, end)
    pred = pd.read_csv(predictions_csv)
    pred = pred[(pred["frame"] >= start) & (pred["frame"] <= end)].copy()
    if pred.empty:
        raise ValueError(f"no predictions in frames {start}-{end} of {predictions_csv}")

    frames = sorted(set(pred["frame"].unique()) & set(gt["frame"].unique()))
    corridor = zone_metrics(gt, pred, frames, CORRIDOR_ZONE)
    approach = zone_metrics(gt, pred, frames, APPROACH_ZONE)
    physics = compute_crowd_physics_metrics(gt, pred, fps=fps)

    return {
        "clip_id": clip_id,
        "video": clip["video"],
        "start_frame": start,
        "end_frame": end,
        "frames_in_clip": end - start + 1,
        "frames_evaluated": len(frames),
        "predictions": int(len(pred)),
        "unique_tracks": int(pred["track_id"].nunique()),
        "mota_pct": corridor["mota_pct"],
        "motp_m": corridor["motp_m"],
        "idf1_pct": corridor["idf1_pct"],
        "id_switches": corridor["id_switches"],
        "false_positives": corridor["false_positives"],
        "misses": corridor["misses"],
        "corridor_gt_observations": corridor["gt_observations"],
        "corridor_recall_pct": corridor["recall_pct"],
        "approach_mota_pct": approach["mota_pct"],
        "approach_idf1_pct": approach["idf1_pct"],
        "approach_misses": approach["misses"],
        "approach_gt_observations": approach["gt_observations"],
        "approach_recall_pct": approach["recall_pct"],
        "density_gt": physics["mean_density_gt"],
        "density_pred": physics["mean_density_pred"],
        "density_mae": physics["density_mae"],
        "flow_gt": physics["mean_flow_gt"],
        "flow_pred": physics["mean_flow_pred"],
        "flow_mae": physics["flow_mae"],
    }


def bottleneck_width_m(video: str) -> float:
    found = re.search(r"_w(\d{3})_", str(video))
    if not found:
        raise ValueError(f"no width like w120 found in {video}")
    return int(found.group(1)) / 100.0


def get_region(video: str, inventory_path: Path = INVENTORY) -> Dict[str, float]:
    inv = pd.read_csv(inventory_path)
    rows = inv[inv["video"].astype(str).str.replace(".mp4", "", regex=False) == Path(str(video)).stem]
    if rows.empty:
        raise ValueError(f"video {video} not found in {inventory_path}")
    row = rows.iloc[0]
    return {"x_min": float(row["gt_x_p1"]), "y_min": float(row["gt_y_p1"]), "y_max": float(row["gt_y_p99"])}


def zone_box(region: Dict[str, float], name: str) -> tuple:
    if name == "approach":
        return (region["x_min"], -1e-9, region["y_min"], region["y_max"])
    return (V2_CORRIDOR_X[0], V2_CORRIDOR_X[1], region["y_min"], region["y_max"])


def in_box(df: pd.DataFrame, box: tuple) -> pd.DataFrame:
    x_lo, x_hi, y_lo, y_hi = box
    return df[(df["x"] >= x_lo) & (df["x"] <= x_hi) & (df["y"] >= y_lo) & (df["y"] <= y_hi)]


def detection_scores(gt: pd.DataFrame, pred: pd.DataFrame, frames: list, box: tuple, max_dist: float) -> Dict[str, Any]:
    """One to one matching per frame inside the box, over every frame of the clip, ignoring track IDs."""
    gt_by_frame = {f: a[["x", "y"]].to_numpy() for f, a in in_box(gt, box).groupby("frame")}
    pred_by_frame = {f: a[["x", "y"]].to_numpy() for f, a in in_box(pred, box).groupby("frame")}
    empty = np.empty((0, 2))
    gt_n = pred_n = hits = 0
    dist_sum = 0.0
    for f in frames:
        a = gt_by_frame.get(f, empty)
        b = pred_by_frame.get(f, empty)
        gt_n += len(a)
        pred_n += len(b)
        if len(a) == 0 or len(b) == 0:
            continue
        d = cdist(a, b)
        r, c = linear_sum_assignment(np.where(d <= max_dist, d, 1e6))
        ok = d[r, c] <= max_dist
        hits += int(ok.sum())
        dist_sum += float(d[r, c][ok].sum())
    return {
        "gt_obs": gt_n,
        "pred_obs": pred_n,
        "hits": hits,
        "recall_pct": round(hits / gt_n * 100.0, 2) if gt_n else None,
        "precision_pct": round(hits / pred_n * 100.0, 2) if pred_n else None,
        "f1_pct": round(2.0 * hits / (gt_n + pred_n) * 100.0, 2) if (gt_n + pred_n) else None,
        "mean_error_m": round(dist_sum / hits, 3) if hits else None,
    }


def density_all_frames(gt: pd.DataFrame, pred: pd.DataFrame, frames: list, width_m: float) -> Dict[str, float]:
    area = (V2_DENSITY_X[1] - V2_DENSITY_X[0]) * width_m

    def per_frame(df: pd.DataFrame, id_col: str) -> pd.Series:
        sel = df[(df["x"] >= V2_DENSITY_X[0]) & (df["x"] <= V2_DENSITY_X[1]) & (df["y"].abs() <= width_m / 2.0)]
        return sel.groupby("frame")[id_col].nunique().reindex(frames, fill_value=0) / area

    dg, dp = per_frame(gt, "id"), per_frame(pred, "track_id")
    return {"gt": round(float(dg.mean()), 3), "pred": round(float(dp.mean()), 3),
            "mae": round(float((dg - dp).abs().mean()), 3)}


def evaluate_v2(predictions_csv: str, clip_id: str, manifest_path: Path = MANIFEST,
                inventory_path: Path = INVENTORY) -> Dict[str, Any]:
    out = evaluate(predictions_csv, clip_id, manifest_path)
    clip = get_clip(clip_id, manifest_path)
    start, end = int(clip["start_frame"]), int(clip["end_frame"])
    video = str(clip["video"])
    gt = load_ground_truth(str(TRAJ_DIR / f"{Path(video).stem}.txt"), start, end)
    pred = pd.read_csv(predictions_csv)
    pred = pred[(pred["frame"] >= start) & (pred["frame"] <= end)].copy()
    all_frames = list(range(start, end + 1))
    eval_frames = sorted(set(pred["frame"].unique()) & set(gt["frame"].unique()))
    region = get_region(video, inventory_path)
    width = bottleneck_width_m(video)

    out["v2_width_m"] = width
    out["v2_frames_without_pred"] = len(set(all_frames) - set(pred["frame"].unique()))
    for name in ("approach", "corridor"):
        box = zone_box(region, name)
        main = detection_scores(gt, pred, all_frames, box, MATCH_DIST_M)
        strict = detection_scores(gt, pred, all_frames, box, STRICT_DIST_M)
        y_ok = lambda df: df[(df["y"] >= box[2]) & (df["y"] <= box[3])]  # noqa: E731
        trk = zone_metrics(y_ok(gt), y_ok(pred), eval_frames, (box[0], box[1]))
        out[f"v2_{name}_gt_obs"] = main["gt_obs"]
        out[f"v2_{name}_pred_obs"] = main["pred_obs"]
        out[f"v2_{name}_recall_pct"] = main["recall_pct"]
        out[f"v2_{name}_precision_pct"] = main["precision_pct"]
        out[f"v2_{name}_f1_pct"] = main["f1_pct"]
        out[f"v2_{name}_recall05_pct"] = strict["recall_pct"]
        out[f"v2_{name}_error_m"] = main["mean_error_m"]
        out[f"v2_{name}_idf1_pct"] = trk["idf1_pct"]
        out[f"v2_{name}_id_switches"] = trk["id_switches"]
    dens = density_all_frames(gt, pred, all_frames, width)
    out["v2_density_gt"], out["v2_density_pred"], out["v2_density_mae"] = dens["gt"], dens["pred"], dens["mae"]
    return out


def check_acceptance(result: Dict[str, Any], pred_name: str) -> bool:
    expected = EXPECTED.get(pred_name)
    if expected is None:
        print(f"No expected values stored for {pred_name}.")
        return False
    ok = True
    print("\nAcceptance check against the saved values")
    for key, want in expected.items():
        got = result[key]
        same = (got == want) if isinstance(want, int) else (got is not None and abs(got - want) <= 0.0051)
        ok &= bool(same)
        print(f"  {'PASS' if same else 'FAIL'}  {key}: expected {want}, got {got}")
    print("ACCEPTANCE:", "PASSED" if ok else "FAILED")
    return ok


def print_report(res: Dict[str, Any]) -> None:
    print(f"\nClip {res['clip_id']}  {res['video']}  frames {res['start_frame']}-{res['end_frame']}")
    print(f"Frames evaluated: {res['frames_evaluated']} of {res['frames_in_clip']}"
          f"  (frames without any prediction are skipped by evaluation.py)")
    print(f"Predictions: {res['predictions']}  unique track IDs: {res['unique_tracks']}")
    print("\nCorridor zone (-0.5 <= x <= 2.2 m)")
    for k in ["mota_pct", "motp_m", "idf1_pct", "id_switches", "false_positives", "misses",
              "corridor_gt_observations", "corridor_recall_pct"]:
        print(f"  {k}: {res[k]}")
    print("\nApproach zone (x < 0 m)")
    for k in ["approach_mota_pct", "approach_idf1_pct", "approach_misses",
              "approach_gt_observations", "approach_recall_pct"]:
        print(f"  {k}: {res[k]}")
    print("\nDensity and flow")
    print(f"  density GT / pred / MAE: {res['density_gt']} / {res['density_pred']} / {res['density_mae']}")
    print(f"  flow GT / pred / MAE: {res['flow_gt']} / {res['flow_pred']} / {res['flow_mae']}")
    if "v2_width_m" in res:
        print_report_v2(res)


def print_report_v2(res: Dict[str, Any]) -> None:
    print(f"\nv2: area covered by ground truth, all {res['frames_in_clip']} frames of the clip counted "
          f"({res['v2_frames_without_pred']} frames have no prediction)")
    for name, label in (("approach", "Approach zone (GT x_min <= x < 0 m)"), ("corridor", "Corridor zone (0 <= x <= 2.2 m)")):
        print(f"\n{label}")
        print(f"  GT observations {res[f'v2_{name}_gt_obs']}, prediction observations {res[f'v2_{name}_pred_obs']}")
        print(f"  recall {res[f'v2_{name}_recall_pct']} %  precision {res[f'v2_{name}_precision_pct']} %  "
              f"F1 {res[f'v2_{name}_f1_pct']} %  (match radius {MATCH_DIST_M} m)")
        print(f"  recall at {STRICT_DIST_M} m: {res[f'v2_{name}_recall05_pct']} %  "
              f"mean position error {res[f'v2_{name}_error_m']} m")
        print(f"  IDF1 {res[f'v2_{name}_idf1_pct']} %  ID switches {res[f'v2_{name}_id_switches']}")
    print(f"\nDensity with the real width ({res['v2_width_m']} m), GT / pred / MAE: "
          f"{res['v2_density_gt']} / {res['v2_density_pred']} / {res['v2_density_mae']}")


def selftest(clip_id: str) -> bool:
    """Feed ground truth back in as predictions. The harness must score it as expected."""
    clip = get_clip(clip_id)
    start, end = int(clip["start_frame"]), int(clip["end_frame"])
    gt = load_ground_truth(str(TRAJ_DIR / f"{Path(str(clip['video'])).stem}.txt"), start, end)
    base = gt.rename(columns={"id": "track_id"})[["frame", "track_id", "x", "y"]].copy()
    tmp = Path(tempfile.mkdtemp())
    checks = []

    def run(name: str, frame_df: pd.DataFrame) -> Dict[str, Any]:
        path = tmp / f"{name}.csv"
        frame_df.to_csv(path, index=False)
        return evaluate_v2(str(path), clip_id)

    perfect = run("perfect", base)
    half = run("half", base[base["frame"] % 2 == 0])
    single = run("single", base.iloc[:1])
    for zone in ("approach", "corridor"):
        if not perfect[f"v2_{zone}_gt_obs"]:
            print(f"  SKIP  {zone}: no ground truth observations in this clip")
            continue
        checks.append((f"perfect predictions, {zone}: recall, precision and recall at {STRICT_DIST_M} m are 100, error is 0",
                       perfect[f"v2_{zone}_recall_pct"] == 100.0 and perfect[f"v2_{zone}_precision_pct"] == 100.0
                       and perfect[f"v2_{zone}_recall05_pct"] == 100.0 and perfect[f"v2_{zone}_error_m"] in (0.0, None)))
        got = half[f"v2_{zone}_recall_pct"]
        checks.append((f"every second frame removed, {zone}: recall about 50 (got {got}), precision 100",
                       got is not None and 45.0 <= got <= 55.0 and half[f"v2_{zone}_precision_pct"] == 100.0))
        got = single[f"v2_{zone}_recall_pct"]
        checks.append((f"one single prediction, {zone}: recall below 5 (got {got})", got is not None and got < 5.0))
    checks.append(("perfect predictions: density MAE is 0", perfect["v2_density_mae"] == 0.0))
    region = get_region(str(clip["video"]))
    shared = set(in_box(gt, zone_box(region, "approach")).index) & set(in_box(gt, zone_box(region, "corridor")).index)
    checks.append((f"approach and corridor zone share no ground truth row (shared rows: {len(shared)})", len(shared) == 0))
    print(f"\nSelf test on clip {clip_id}")
    print(f"  legacy approach recall with every second frame removed: {half['approach_recall_pct']} % "
          f"(frames are skipped), v2: {half['v2_approach_recall_pct']} %")
    ok = True
    for text, passed in checks:
        ok &= bool(passed)
        print(f"  {'PASS' if passed else 'FAIL'}  {text}")
    print("SELFTEST:", "PASSED" if ok else "FAILED")
    return ok


def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", default=None, help="predictions CSV (frame, track_id, x, y, ...)")
    p.add_argument("--clip", required=True, help="clip_id from clips/clips_manifest.csv")
    p.add_argument("--acceptance", action="store_true", help="compare with the saved EXP-01 / small-416 values")
    p.add_argument("--selftest", action="store_true", help="score ground truth as predictions and check the result")
    p.add_argument("--log", action="store_true", help="append the result to results/runs.csv")
    p.add_argument("--model", default="")
    p.add_argument("--imgsz", default="")
    p.add_argument("--conf", default="")
    p.add_argument("--preprocessing", default="none")
    p.add_argument("--tracker-config", default="")
    p.add_argument("--cpu-fps", default="")
    p.add_argument("--latency-ms", default="")
    p.add_argument("--notes", default="")
    args = p.parse_args(argv)

    if args.selftest:
        return 0 if selftest(args.clip) else 1
    if not args.pred:
        p.error("--pred is required unless --selftest is used")

    res = evaluate_v2(args.pred, args.clip)
    print_report(res)

    if args.acceptance and not check_acceptance(res, Path(args.pred).name):
        print("Not logging because the acceptance check did not pass.")
        return 1

    if args.log:
        row = {k: res[k] for k in [
            "clip_id", "mota_pct", "motp_m", "idf1_pct", "id_switches", "false_positives", "misses",
            "corridor_recall_pct", "approach_mota_pct", "approach_idf1_pct", "approach_recall_pct",
            "approach_misses", "density_mae", "flow_mae", "predictions", "unique_tracks",
            "frames_evaluated", "frames_in_clip"] + V2_LOG_KEYS}
        row.update({"model": args.model, "imgsz": args.imgsz, "conf": args.conf,
                    "preprocessing": args.preprocessing, "tracker_config": args.tracker_config,
                    "cpu_fps": args.cpu_fps, "latency_ms": args.latency_ms, "notes": args.notes})
        print("\nLogged as", append_run(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
