"""Verify the clips, comparison matrix and simulation-input contract."""

import pandas as pd

from export_netlogo import METHODS
from prepare_windows import APPROACH, FPS, MANIFEST, ROOT, WINDOW, WIDTH
from run_windows import OUTPUT, WINDOWS


def verify():
    clips = pd.read_csv(MANIFEST)
    metrics = pd.read_csv(OUTPUT / "cv_comparison_summary.csv")
    keys = set(metrics[["clip_id", "method"]].itertuples(index=False, name=None))
    if len(clips) != 5 or len(metrics) != 20 or keys != {(c, m) for c in clips.clip_id for m in METHODS}:
        raise ValueError("Expected five clips and all twenty source combinations.")
    low_x, _, low_y, high_y = APPROACH
    for clip in clips.itertuples():
        gt = pd.read_csv(ROOT / clip.slice_path)
        assert list(sorted(gt.frame.unique())) == list(range(clip.start_frame, clip.end_frame + 1))
        assert clip.end_frame - clip.start_frame + 1 == WINDOW and clip.fps == FPS
        assert (ROOT / clip.clip_path).is_file()
        folder = WINDOWS / clip.clip_id
        observed = pd.read_csv(folder / "observed_exits.csv")
        assert observed.id.is_unique and observed.t_s.between(0, 10).all()
        for row in metrics.loc[metrics.clip_id == clip.clip_id].itertuples():
            files = folder / row.method
            initial = pd.read_csv(files / "initial_occupants.csv")
            arrivals = pd.read_csv(files / "arrivals.csv")
            assert len(initial) == row.initial_agents and len(arrivals) == row.arriving_agents
            assert len(observed) == row.observed_exits
            assert pd.concat([initial.id, arrivals.id]).is_unique
            assert initial.x_m.between(low_x, 1, inclusive="left").all()
            assert initial.y_m.between(low_y, high_y).all()
            assert initial.loc[initial.x_m >= 0, "y_m"].abs().le(WIDTH / 2).all()
            assert arrivals.x_m.between(low_x, 0, inclusive="left").all()
            assert arrivals.y_m.between(low_y, high_y).all()
            assert arrivals.tick.between(0, 49).all()
            assert ((arrivals.tick * 0.2 - arrivals.t_s).abs() < 1e-9).all()
    print("Verified five clips, twenty matched inputs and five PeTrack crossing series.")


if __name__ == "__main__":
    verify()
