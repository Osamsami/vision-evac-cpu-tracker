"""Pixel to metre mapping fitted on the green hats that everybody wears in the Juelich 2021 videos.

Usage:
    python cv/mapping.py --fit
    python cv/mapping.py --check
    python cv/mapping.py --remap data/processed/cv/legacy/predictions_best.csv --out data/processed/cv/legacy/cv/exp01_remapped.csv

The old mapping in tracker.py puts the neck entrance at the wrong place in the image. Here a smooth third
degree polynomial, which also covers the lens distortion, is fitted to pairs of hat and ground truth position.
Only frames outside the clips of clips/clips_manifest.csv are used for fitting. --check tests on clip frames.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from evaluation import load_ground_truth

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "data" / "raw" / "juelich_2021" / "videos"
TRAJ_DIR = ROOT / "data" / "raw" / "juelich_2021" / "trajectories"
MANIFEST = ROOT / "data" / "clips" / "legacy" / "clips_manifest.csv"
MAPPING = ROOT / "data" / "clips" / "legacy" / "mapping_v2.json"
CHECK_DIR = ROOT / "data" / "clips" / "legacy" / "mapping_check_v2"

# Frames for fitting. None of them lies inside a clip.
FIT_FRAMES = {"4D010_w120_l200_h0": range(600, 1400, 40), "4D020_w120_l200_h1": range(400, 1120, 40),
              "4D030_w080_l200_h0": range(600, 1500, 50)}
# Rough start, only used to pair hats with people for the first time: px per metre, entrance x and y in pixels.
START = (230.6, 2053.9, 1092.0)
START_DISTORTION = (0.13, -3.779)
START_ANGLE = -0.041


def find_hats(image: np.ndarray) -> np.ndarray:
    """Pixel centres of the green hats."""
    mask = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (35, 70, 70), (80, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    return np.array([centres[i] for i in range(1, n) if 600 < stats[i, cv2.CC_STAT_AREA] < 8000]).reshape(-1, 2)


def rough_world_to_pixel(xy: np.ndarray) -> np.ndarray:
    scale, x0, y0 = START
    c, s = np.cos(START_ANGLE), np.sin(START_ANGLE)
    u = (x0 + scale * (-xy[:, 1] * c - xy[:, 0] * s) - 2000) / 2000
    v = (y0 + scale * (-xy[:, 0] * c + xy[:, 1] * s) - 1500) / 2000
    r2 = u * u + v * v
    f = 1 + START_DISTORTION[0] * r2 + START_DISTORTION[1] * r2 * r2
    return np.column_stack([2000 + 2000 * u * f, 1500 + 2000 * v * f])


def features(px: np.ndarray) -> np.ndarray:
    u = (np.asarray(px, dtype=float) - np.array([2000.0, 1500.0])) / 1000.0
    return np.stack([u[:, 0] ** i * u[:, 1] ** j for i in range(4) for j in range(4 - i)], axis=1)


def pixels_to_world(px: np.ndarray, coefficients: np.ndarray = None) -> np.ndarray:
    """Array of pixel positions (n, 2) to metres (n, 2), entrance of the neck at x = 0."""
    if coefficients is None:
        coefficients = np.array(json.loads(MAPPING.read_text())["coefficients"])
    return features(px) @ coefficients


def hats_and_people(frames: Dict[str, Iterable[int]]) -> List[Tuple[str, int, np.ndarray, np.ndarray]]:
    out = []
    for stem, numbers in frames.items():
        gt = load_ground_truth(str(TRAJ_DIR / f"{stem}.txt"))
        cap = cv2.VideoCapture(str(VIDEO_DIR / f"{stem}.mp4"))
        for number in numbers:
            cap.set(cv2.CAP_PROP_POS_FRAMES, number)
            ok, image = cap.read()
            if ok:
                out.append((stem, number, find_hats(image), gt.loc[gt["frame"] == number, ["x", "y"]].to_numpy()))
        cap.release()
    return out


def fit() -> None:
    data = hats_and_people(FIT_FRAMES)
    total = sum(len(people) for *_, people in data)
    pairs = []
    for _, _, hats, people in data:
        d, i = cKDTree(hats).query(rough_world_to_pixel(people))
        pairs.append((hats[i[d < 40]], people[d < 40]))
    for radius in (0.3, 0.2, 0.15, 0.12, 0.12):
        px, world = np.vstack([p[0] for p in pairs]), np.vstack([p[1] for p in pairs])
        coefficients, *_ = np.linalg.lstsq(features(px), world, rcond=None)
        pairs = []
        for _, _, hats, people in data:
            d, i = cKDTree(pixels_to_world(hats, coefficients)).query(people)
            pairs.append((hats[i[d < radius]], people[d < radius]))
    used = sum(len(p[0]) for p in pairs)
    MAPPING.write_text(json.dumps({"coefficients": coefficients.round(8).tolist(), "pairs_used": used,
                                   "people_in_fit_frames": total,
                                   "fit_frames": {k: [int(min(v)), int(max(v)), len(v)] for k, v in FIT_FRAMES.items()}},
                                  indent=1))
    print(f"{used} of {total} people paired with a hat, saved {MAPPING.relative_to(ROOT).as_posix()}")


def check() -> None:
    from tracker import pixel_to_world

    rows = []
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    for clip in pd.read_csv(MANIFEST).itertuples():
        stem = Path(clip.video).stem
        frames = range(clip.start_frame + 5, clip.end_frame, 30)
        new, old = [], []
        for _, _, hats, people in hats_and_people({stem: frames}):
            new.append(cKDTree(pixels_to_world(hats)).query(people)[0])
            old.append(cKDTree(np.array([pixel_to_world(*h) for h in hats])).query(people)[0])
        new, old = np.concatenate(new), np.concatenate(old)
        rows.append({"clip_id": clip.clip_id, "frames": len(frames), "people": len(new),
                     "new_median_m": np.median(new), "new_within_0.15m_pct": (new < 0.15).mean() * 100,
                     "old_median_m": np.median(old), "old_within_0.15m_pct": (old < 0.15).mean() * 100})
        draw(clip.clip_id, stem, (clip.start_frame + clip.end_frame) // 2)
    table = pd.DataFrame(rows).round(3)
    table.to_csv(ROOT / "data" / "clips" / "legacy" / "mapping_v2_check.csv", index=False)
    print("Distance from every person to the nearest mapped hat\n", table.to_string(index=False))


def draw(clip_id: str, stem: str, number: int) -> None:
    """Mark every hat whose mapped position has a person within 0.15 m in magenta, other hats in red."""
    cap = cv2.VideoCapture(str(VIDEO_DIR / f"{stem}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, number)
    ok, image = cap.read()
    cap.release()
    if not ok:
        return
    people = load_ground_truth(str(TRAJ_DIR / f"{stem}.txt"), number, number)[["x", "y"]].to_numpy()
    hats = find_hats(image)
    near = cKDTree(people).query(pixels_to_world(hats))[0] < 0.15
    for (x, y), good in zip(hats, near):
        cv2.circle(image, (int(x), int(y)), 40, (255, 0, 255) if good else (0, 0, 255), 5)
    grid = np.stack(np.meshgrid(np.arange(1500, 2600, 4), np.arange(500, 1300, 4)), -1).reshape(-1, 2)
    for px, py in grid[np.abs(pixels_to_world(grid)[:, 0]) < 0.01]:
        cv2.circle(image, (int(px), int(py)), 4, (0, 165, 255), -1)
    cv2.imwrite(str(CHECK_DIR / f"{clip_id}_frame{number}.jpg"), cv2.resize(image, (1600, 1200)),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def remap(source: Path, target: Path) -> None:
    table = pd.read_csv(source)
    table[["x", "y"]] = pixels_to_world(table[["x_px", "y_px"]].to_numpy()).round(3)
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, index=False)
    print(f"Remapped {len(table)} rows to {target}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--remap", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.fit:
        fit()
    if args.check:
        check()
    if args.remap:
        if not args.out:
            p.error("--remap needs --out")
        remap(args.remap, args.out)


if __name__ == "__main__":
    main()
