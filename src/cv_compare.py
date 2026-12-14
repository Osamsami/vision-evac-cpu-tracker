"""Score the detector setups of cv_run.py on all clips with harness v2.

Usage:
    python src/cv_compare.py
    python src/cv_compare.py --log

Writes results/cv/comparison.csv. With --log every run is also appended to results/runs.csv.
"""

import argparse
from pathlib import Path

import pandas as pd

import eval_harness
from cv_run import OUT_DIR, SETUPS

CLIPS = ["C01", "C02", "C03", "C04", "C05"]
LABELS = {"full640": ("yolov8s", "640", "mapping v2", "Whole frame at 640 px"),
          "tiles3": ("yolov8s", "640", "mapping v2, 3x3 tiles", "3 x 3 tiles at 640 px"),
          "hats": ("none", "", "mapping v2, green hat colour", "Colour reference, only for this dataset")}
COLUMNS = ["v2_approach_recall_pct", "v2_approach_precision_pct", "v2_approach_idf1_pct", "v2_corridor_recall_pct",
           "v2_corridor_precision_pct", "v2_corridor_idf1_pct", "v2_density_mae", "flow_mae", "predictions",
           "unique_tracks"]


def log_run(path: Path, setup: str, clip: str, speed: pd.Series) -> None:
    model, imgsz, preprocessing, note = LABELS[setup]
    s = SETUPS[setup]
    eval_harness.main(["--pred", str(path), "--clip", clip, "--log", "--model", model, "--imgsz", imgsz,
                       "--conf", "" if setup == "hats" else str(s["conf"]), "--preprocessing", preprocessing,
                       "--tracker-config", f"bytetrack high {s['high']} low {s['low']} new {s['new']}",
                       "--cpu-fps", str(speed["fps"]), "--latency-ms", str(speed["latency_ms"]), "--notes", note])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", action="store_true")
    args = p.parse_args()
    speeds = pd.read_csv(OUT_DIR / "speed.csv").drop_duplicates(["setup", "clip_id"], keep="last")
    speeds = speeds.set_index(["setup", "clip_id"])
    rows = []
    for setup in SETUPS:
        for clip in CLIPS:
            path = OUT_DIR / f"{setup}_{clip}.csv"
            if not path.exists():
                print(f"{path.name} is missing, skipped")
                continue
            res = eval_harness.evaluate_v2(str(path), clip)
            rows.append({"setup": setup, "clip_id": clip, **{k: res[k] for k in COLUMNS},
                         "fps": speeds.loc[(setup, clip), "fps"]})
            if args.log:
                log_run(path, setup, clip, speeds.loc[(setup, clip)])
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "comparison.csv", index=False)
    print(table.to_string(index=False))
    print("\nMean over the clips\n", table.groupby("setup")[COLUMNS[:8] + ["fps"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
