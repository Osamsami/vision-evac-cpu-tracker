"""Evaluate a predictions CSV against PeTrack ground truth for one clip of clips/clips_manifest.csv.

Usage:
    python src/eval_harness.py --pred results/predictions_best.csv --clip C01
    python src/eval_harness.py --pred results/predictions_best.csv --clip C01 --acceptance
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import compute_crowd_physics_metrics, compute_mot_metrics, load_ground_truth  # noqa: E402
from run_log import append_run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "clips" / "clips_manifest.csv"
TRAJ_DIR = ROOT / "Data" / "juelich_2021" / "trajectories"

CORRIDOR_ZONE = (-0.5, 2.2)
APPROACH_ZONE = (-50.0, -1e-9)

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


def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", required=True, help="predictions CSV (frame, track_id, x, y, ...)")
    p.add_argument("--clip", required=True, help="clip_id from clips/clips_manifest.csv")
    p.add_argument("--acceptance", action="store_true", help="compare with the saved EXP-01 / small-416 values")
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

    res = evaluate(args.pred, args.clip)
    print_report(res)

    if args.acceptance and not check_acceptance(res, Path(args.pred).name):
        print("Not logging because the acceptance check did not pass.")
        return 1

    if args.log:
        row = {k: res[k] for k in [
            "clip_id", "mota_pct", "motp_m", "idf1_pct", "id_switches", "false_positives", "misses",
            "corridor_recall_pct", "approach_mota_pct", "approach_idf1_pct", "approach_recall_pct",
            "approach_misses", "density_mae", "flow_mae", "predictions", "unique_tracks",
            "frames_evaluated", "frames_in_clip"]}
        row.update({"model": args.model, "imgsz": args.imgsz, "conf": args.conf,
                    "preprocessing": args.preprocessing, "tracker_config": args.tracker_config,
                    "cpu_fps": args.cpu_fps, "latency_ms": args.latency_ms, "notes": args.notes})
        print("\nLogged as", append_run(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
