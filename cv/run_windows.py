"""Run the matched five-window CPU benchmark and export NetLogo inputs."""

import argparse

import pandas as pd
from evaluate_unified import OUT as VERIFIED_OUT, detection_scores, in_box
from export_netlogo import METHODS, export, observed_exits, stitch_tracks
from prepare_windows import APPROACH, DATA, MANIFEST, ROOT

OUTPUT = DATA / "processed" / "cv"
WINDOWS = OUTPUT / "windows"


def main():
    import cv2
    import torch
    from cv_run import run

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reuse", action="store_true", help="Reuse existing complete tracking files.")
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    new_windows = VERIFIED_OUT / "window_exports"
    new_windows.mkdir(parents=True, exist_ok=False)
    summary = []
    for clip in pd.read_csv(MANIFEST).itertuples():
        frames = list(range(clip.start_frame, clip.end_frame + 1))
        gt = pd.read_csv(ROOT / clip.slice_path)
        destination = new_windows / clip.clip_id
        destination.mkdir(exist_ok=True)
        exits = observed_exits(gt, clip.start_frame, destination / "observed_exits.csv")
        rows = []
        for method in METHODS:
            folder = destination / method
            folder.mkdir(exist_ok=True)
            if method == "petrack":
                tracks = gt.rename(columns={"id": "track_id"})
            else:
                path = WINDOWS / f"{method}_{clip.clip_id}.csv"
                if not (args.reuse and path.is_file()):
                    print(f"{clip.clip_id} {method}: tracking", flush=True)
                    path = run(clip.clip_id, method, "data/weights/yolov8s.pt",
                               manifest=MANIFEST, out_dir=new_windows)
                tracks = pd.read_csv(path)
            tracks = tracks.loc[tracks.frame.isin(frames)].dropna(subset=["frame", "track_id", "x", "y"])
            scores = detection_scores(gt, tracks, frames, APPROACH)
            track_count = in_box(tracks, APPROACH).track_id.nunique()
            prepared, joins = (tracks, 0) if method == "petrack" else stitch_tracks(tracks)
            initial, arrivals = export(prepared, clip.start_frame, folder)
            rows.append({
                "clip_id": clip.clip_id, "phase": clip.phase, "mean_approach": clip.mean_approach,
                "method": method, "recall_pct": scores["recall_pct"], "precision_pct": scores["precision_pct"],
                "f1_pct": scores["f1_pct"], "approach_tracks": track_count, "joins": joins,
                "initial_agents": initial, "arriving_agents": arrivals, "observed_exits": exits,
            })
            print(f"{clip.clip_id} {method}: recall={scores['recall_pct']}%, initial={initial}, "
                  f"arrivals={arrivals}, observed exits={exits}", flush=True)
        summary.extend(rows)
        pd.DataFrame(summary).to_csv(new_windows / "cv_comparison_summary.csv", index=False)


if __name__ == "__main__":
    main()
