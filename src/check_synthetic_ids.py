"""Read-only check for track IDs that may come from the fallback in tracker.py.

When ByteTrack returns no IDs for a frame, tracker.py gives the raw detections the IDs 1..n.
These numbers can collide with real track IDs. The CSV does not store which rows were affected,
so this is a heuristic: a frame whose IDs are exactly 1..n, after the first frame of the file
(where real IDs start at 1 too), is suspicious.

Usage:
    python src/check_synthetic_ids.py results/predictions_best.csv
"""

import sys

import pandas as pd


def check(path: str) -> None:
    df = pd.read_csv(path)
    first = int(df["frame"].min())
    suspect = []
    for frame, group in df.groupby("frame"):
        if frame == first:
            continue
        ids = sorted(group["track_id"].tolist())
        if ids == list(range(1, len(ids) + 1)):
            suspect.append((int(frame), len(ids)))

    rows = sum(n for _, n in suspect)
    print(f"File: {path}")
    print(f"Frames with predictions: {df['frame'].nunique()}  rows: {len(df)}  unique IDs: {df['track_id'].nunique()}")
    print(f"Suspicious frames (IDs exactly 1..n, first frame excluded): {len(suspect)}")
    print(f"Rows in those frames: {rows} ({rows / len(df) * 100:.1f}% of all rows)")
    if suspect:
        print("First suspicious frames (frame, n):", suspect[:10])
    print("This is only a heuristic. To know for sure, tracker.py would need to log which rows had no ByteTrack ID.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    check(sys.argv[1])
