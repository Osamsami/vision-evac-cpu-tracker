"""Extract five matched windows from the longest intact recording."""

import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import pandas as pd

from evaluation import load_ground_truth

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CLIPS = DATA / "clips"
MANIFEST = CLIPS / "clips_manifest.csv"
RAW = DATA / "raw" / "juelich_2021"
STEM = "4D010_w120_l200_h0"
FPS = 25
WINDOW = 250
APPROACH = (-6.39, -1e-9, -3.36, 2.88)
EXIT_X = 1.0
WIDTH = 1.2


def prepare():
    source = RAW / "videos" / f"{STEM}.mp4"
    trajectory = RAW / "trajectories" / f"{STEM}.txt"
    gt = load_ground_truth(trajectory)
    first, last = int(gt.frame.min()), int(gt.frame.max())
    cap = cv2.VideoCapture(str(source))
    frame_count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    last = min(last, frame_count - 1)
    if fps != FPS or last - first + 1 < 5 * WINDOW:
        raise ValueError("The source needs 25 FPS and five non-overlapping 250-frame windows.")
    if gt.frame.nunique() != gt.frame.max() - gt.frame.min() + 1:
        raise ValueError("PeTrack coverage has frame gaps.")

    final_start = last - WINDOW + 1
    starts = [0, 750, 1500, 2250, final_start]
    if final_start < starts[-2] + WINDOW:
        starts = [round(first + i * (final_start - first) / 4) for i in range(5)]
    rows = []
    lo, hi, y0, y1 = APPROACH
    for i, start in enumerate(starts, 1):
        key = f"W{i:02d}"
        end = start + WINDOW - 1
        sl = gt.loc[gt.frame.between(start, end)].copy()
        sl["t_s"] = (sl.frame - start) / FPS
        observed = sl[sl.x.between(lo, hi) & sl.y.between(y0, y1)]
        counts = observed.groupby("frame").id.nunique().reindex(range(start, end + 1), fill_value=0)
        early, late = counts.iloc[:25].mean(), counts.iloc[-25:].mean()
        slope = late - early
        phase = "buildup" if slope > 5 else "dissipation" if slope < -5 else "steady"
        output = CLIPS / f"{key}.mp4"
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-ss", str(start / FPS),
             "-i", str(source), "-frames:v", str(WINDOW), "-an", "-vf", "scale=1000:750",
             "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(output)], check=True
        )
        clip = cv2.VideoCapture(str(output))
        decoded = 0
        while clip.grab():
            decoded += 1
        out_fps = clip.get(cv2.CAP_PROP_FPS)
        clip.release()
        if decoded != WINDOW or out_fps != FPS:
            raise RuntimeError(f"{key}: {decoded} decoded frames at {out_fps} FPS")
        slice_path = CLIPS / f"{key}_petrack.csv"
        sl.to_csv(slice_path, index=False)
        rows.append({
            "clip_id": key, "video": source.name, "source_path": source.relative_to(ROOT).as_posix(),
            "ground_truth_path": trajectory.relative_to(ROOT).as_posix(),
            "clip_path": output.relative_to(ROOT).as_posix(), "slice_path": slice_path.relative_to(ROOT).as_posix(),
            "start_frame": start, "end_frame": end, "start_s": start / FPS, "end_s": (end + 1) / FPS,
            "n_frames": WINDOW, "fps": FPS, "phase": phase, "n_gt_ids": sl.id.nunique(),
            "mean_approach": round(counts.mean(), 2), "peak_approach": int(counts.max()),
            "start_approach": round(early, 2), "end_approach": round(late, 2),
        })
        print(f"{key}: {start / FPS:.2f} to {(end + 1) / FPS:.2f} s, {phase}, "
              f"approach occupancy {early:.1f} to {late:.1f}", flush=True)
    pd.DataFrame(rows).to_csv(MANIFEST, index=False)


if __name__ == "__main__":
    prepare()
