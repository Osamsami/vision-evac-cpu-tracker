"""Draw the PeTrack ground truth on one video frame of each clip, using the pixel mapping of tracker.py.

The mapping (272 px/m) was made for 4D010 only. Look at the images and decide per video if it holds.
Images go to clips/mapping_check/. No detector is run.

Usage:
    python cv/verify_mapping.py
    python cv/verify_mapping.py --clip C05
"""

import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import load_ground_truth  # noqa: E402
from tracker import ORIGIN_X_PX, ORIGIN_Y_PX, SCALE_PX_PER_METER, world_to_pixel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "data" / "raw" / "juelich_2021" / "videos"
TRAJ_DIR = ROOT / "data" / "raw" / "juelich_2021" / "trajectories"
MANIFEST = ROOT / "data" / "clips" / "legacy" / "clips_manifest.csv"
OUT_DIR = ROOT / "data" / "clips" / "legacy" / "mapping_check"


def draw_check(clip: pd.Series) -> Path:
    stem = Path(clip["video"]).stem
    frame_idx = (int(clip["start_frame"]) + int(clip["end_frame"])) // 2
    cap = cv2.VideoCapture(str(VIDEO_DIR / clip["video"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"could not read frame {frame_idx} of {clip['video']}")

    gt = load_ground_truth(str(TRAJ_DIR / f"{stem}.txt"), frame_idx, frame_idx)
    for _, p in gt.iterrows():
        px, py = world_to_pixel(float(p["x"]), float(p["y"]))
        cv2.circle(frame, (int(px), int(py)), 18, (255, 0, 255), 4)

    y_in = int(ORIGIN_Y_PX)
    y_out = int(ORIGIN_Y_PX - 2.0 * SCALE_PX_PER_METER)
    x_l = int(ORIGIN_X_PX - 0.6 * SCALE_PX_PER_METER)
    x_r = int(ORIGIN_X_PX + 0.6 * SCALE_PX_PER_METER)
    cv2.rectangle(frame, (x_l, y_out), (x_r, y_in), (0, 255, 255), 4)
    cv2.line(frame, (x_l - 300, y_in), (x_r + 300, y_in), (0, 165, 255), 4)
    cv2.line(frame, (x_l - 300, y_out), (x_r + 300, y_out), (0, 255, 0), 4)
    cv2.putText(frame, f"{clip['clip_id']} {stem} frame {frame_idx} GT people: {len(gt)}",
                (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 6)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{clip['clip_id']}_frame{frame_idx}.jpg"
    small = cv2.resize(frame, (1600, 1200))
    cv2.imwrite(str(out), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", default=None, help="only this clip_id")
    args = parser.parse_args()

    manifest = pd.read_csv(MANIFEST)
    if args.clip:
        manifest = manifest[manifest["clip_id"] == args.clip]
    for _, clip in manifest.iterrows():
        print("Wrote", draw_check(clip))
    print("\nWhat to look for: magenta circles on the heads, the orange line (x = 0 m) at the start of the")
    print("bottleneck and the green line (x = 2 m) at its end. Lens distortion shifts circles near the")
    print("edges also for 4D010. If a whole video is shifted or scaled, its mapping is not valid.")


if __name__ == "__main__":
    main()
