"""Build clips/video_inventory.csv and clips/clips_manifest.csv.

The inventory is read from the videos (OpenCV, read only) and the PeTrack files.
Clip windows are chosen from the ground truth, not by hand. The reference clip is fixed.

Usage:
    python cv/build_clips.py
    python cv/build_clips.py --previews
"""

import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import load_ground_truth  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "data" / "raw" / "juelich_2021" / "videos"
TRAJ_DIR = ROOT / "data" / "raw" / "juelich_2021" / "trajectories"
CLIPS_DIR = ROOT / "data" / "clips" / "legacy"

WINDOW = 250
STEP = 25
TAIL_MIN_CROSSINGS = 5
REFERENCE_VIDEO = "4D010_w120_l200_h0"
MAPPING_STATUS_OTHER = "visual_ok"

CLIP_PLAN = [
    ("C01", "4D010_w120_l200_h0", "reference", (300, 549)),
    ("C02", "4D010_w120_l200_h0", "queue_shrinking", None),
    ("C03", "4D020_w120_l200_h1", "queue_tail", None),
    ("C04", "4D020_w120_l200_h1", "peak_flow", None),
    ("C05", "4D030_w080_l200_h0", "peak_flow", None),
]


def read_video_info(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    info = {
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def build_inventory() -> tuple:
    rows, gts = [], {}
    for vpath in sorted(VIDEO_DIR.glob("*.mp4")):
        info = read_video_info(vpath)
        tpath = TRAJ_DIR / f"{vpath.stem}.txt"
        row = {
            "video": vpath.name,
            "fps": info["fps"],
            "frames": info["frames"],
            "duration_s": round(info["frames"] / info["fps"], 2) if info["fps"] else None,
            "width": info["width"],
            "height": info["height"],
            "trajectory_file": tpath.name,
            "trajectory_found": tpath.exists(),
        }
        if tpath.exists():
            gt = load_ground_truth(str(tpath))
            gts[vpath.stem] = gt
            row.update({
                "gt_rows": len(gt),
                "gt_unique_ids": int(gt["id"].nunique()),
                "gt_frame_min": int(gt["frame"].min()),
                "gt_frame_max": int(gt["frame"].max()),
                "usable_end_frame": int(min(info["frames"] - 1, gt["frame"].max())),
                "gt_x_p1": round(float(gt["x"].quantile(0.01)), 2),
                "gt_x_p99": round(float(gt["x"].quantile(0.99)), 2),
                "gt_y_p1": round(float(gt["y"].quantile(0.01)), 2),
                "gt_y_p99": round(float(gt["y"].quantile(0.99)), 2),
            })
        rows.append(row)
    return pd.DataFrame(rows), gts


def frame_features(gt: pd.DataFrame) -> pd.DataFrame:
    gt = gt.sort_values(["id", "frame"])
    index = range(int(gt["frame"].min()), int(gt["frame"].max()) + 1)
    approach = gt[gt["x"] < 0].groupby("frame")["id"].nunique()
    corridor = gt[(gt["x"] >= 0) & (gt["x"] <= 2.0)].groupby("frame")["id"].nunique()
    prev_x = gt.groupby("id")["x"].shift(1)
    crossings = gt[(prev_x < 1.0) & (gt["x"] >= 1.0)].groupby("frame").size()
    return pd.DataFrame({
        "approach": approach.reindex(index, fill_value=0),
        "corridor": corridor.reindex(index, fill_value=0),
        "crossings": crossings.reindex(index, fill_value=0),
    })


def window_features(feat: pd.DataFrame, start: int, end: int) -> dict:
    w = feat.loc[start:end]
    q = max(1, len(w) // 4)
    return {
        "mean_approach": round(float(w["approach"].mean()), 1),
        "mean_corridor": round(float(w["corridor"].mean()), 1),
        "crossings": int(w["crossings"].sum()),
        "approach_slope": round(float(w["approach"].iloc[-q:].mean() - w["approach"].iloc[:q].mean()), 1),
    }


def phase_matches(phase: str, wf: dict) -> bool:
    if phase == "queue_growing":
        return wf["approach_slope"] > 0
    if phase == "queue_tail":
        return wf["crossings"] >= TAIL_MIN_CROSSINGS
    if phase == "queue_shrinking":
        return wf["approach_slope"] < 0
    if phase == "peak_flow":
        return wf["crossings"] > 0
    return True


def pick_window(feat: pd.DataFrame, phase: str, first: int, last: int, taken: list) -> tuple:
    keys = {
        "peak_flow": lambda f: (f["crossings"], f["mean_corridor"]),
        "queue_growing": lambda f: (f["approach_slope"],),
        "queue_shrinking": lambda f: (-f["approach_slope"],),
        "queue_tail": lambda f: (-f["mean_approach"],),
    }
    candidates = []
    for s in range(first, last - WINDOW + 2, STEP):
        e = s + WINDOW - 1
        if any(s <= te and e >= ts for ts, te in taken):
            continue
        wf = window_features(feat, s, e)
        if phase == "queue_tail" and wf["crossings"] < TAIL_MIN_CROSSINGS:
            continue
        candidates.append((keys[phase](wf), s, e))
    if not candidates:
        raise RuntimeError(f"no free {WINDOW}-frame window for phase {phase}")
    _, s, e = max(candidates)
    return s, e


def build_manifest(inventory: pd.DataFrame, gts: dict) -> pd.DataFrame:
    rows, taken = [], {}
    feats = {stem: frame_features(gt) for stem, gt in gts.items()}
    for clip_id, stem, phase, fixed in CLIP_PLAN:
        inv = inventory[inventory["video"] == f"{stem}.mp4"]
        if inv.empty or not bool(inv.iloc[0]["trajectory_found"]):
            print(f"Skipping {clip_id}: video or trajectory file for {stem} not found")
            continue
        inv = inv.iloc[0]
        first, last = int(inv["gt_frame_min"]), int(inv["usable_end_frame"])
        if fixed:
            start, end = fixed
            if start < first or end > last:
                raise RuntimeError(f"{clip_id}: frames {start}-{end} outside usable range {first}-{last}")
        else:
            start, end = pick_window(feats[stem], phase, first, last, taken.get(stem, []))
        taken.setdefault(stem, []).append((start, end))

        gt = gts[stem]
        in_clip = gt[(gt["frame"] >= start) & (gt["frame"] <= end)]
        wf = window_features(feats[stem], start, end)
        if fixed:
            note = "fixed, same window as EXP-01"
        elif not phase_matches(phase, wf):
            note = "WARNING: best free window does not really show this phase"
            print(f"Warning: {clip_id} ({phase}) is only the best free window, its counts do not show the phase clearly.")
        else:
            note = "window chosen from ground truth counts"
        rows.append({
            "clip_id": clip_id,
            "video": f"{stem}.mp4",
            "start_frame": start,
            "end_frame": end,
            "n_frames": end - start + 1,
            "fps": inv["fps"],
            "phase": phase,
            "n_gt_ids": int(in_clip["id"].nunique()),
            "ped_in_approach_start": int(feats[stem].loc[start, "approach"]),
            "ped_in_corridor_start": int(feats[stem].loc[start, "corridor"]),
            "crossings_x1m": wf["crossings"],
            "approach_slope": wf["approach_slope"],
            "mapping_status": "reference" if stem == REFERENCE_VIDEO else MAPPING_STATUS_OTHER,
            "note": note,
        })
    return pd.DataFrame(rows)


def export_previews(manifest: pd.DataFrame, size: tuple = (640, 480)) -> None:
    import imageio

    out_dir = CLIPS_DIR / "previews"
    out_dir.mkdir(parents=True, exist_ok=True)
    for _, clip in manifest.iterrows():
        cap = cv2.VideoCapture(str(VIDEO_DIR / clip["video"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(clip["start_frame"]))
        path = out_dir / f"{clip['clip_id']}.mp4"
        with imageio.get_writer(str(path), fps=float(clip["fps"]), codec="libx264",
                                quality=8, pixelformat="yuv420p") as writer:
            for _ in range(int(clip["n_frames"])):
                ok, frame = cap.read()
                if not ok:
                    break
                writer.append_data(cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2RGB))
        cap.release()
        print("Preview written:", path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--previews", action="store_true", help="also write small preview mp4 files (not tracked by git)")
    args = parser.parse_args()

    CLIPS_DIR.mkdir(exist_ok=True)
    inventory, gts = build_inventory()
    inventory.to_csv(CLIPS_DIR / "video_inventory.csv", index=False)
    print("\nVideo inventory")
    print(inventory.to_string(index=False))

    manifest = build_manifest(inventory, gts)
    manifest.to_csv(CLIPS_DIR / "clips_manifest.csv", index=False)
    print("\nClip manifest")
    print(manifest.to_string(index=False))

    for _, inv in inventory.iterrows():
        if inv["trajectory_found"] and inv["gt_frame_max"] != inv["frames"] - 1:
            print(f"\nNote: {inv['video']} has {inv['frames']} video frames and ground truth frames "
                  f"{inv['gt_frame_min']}-{inv['gt_frame_max']}.")

    if args.previews:
        export_previews(manifest)


if __name__ == "__main__":
    main()
