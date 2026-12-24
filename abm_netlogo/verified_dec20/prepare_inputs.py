"""Prepare immutable schedules and reference observations. Execute only in Phase 3."""
import argparse, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "data/processed/netlogo/verified_dec20"
CV = ROOT / "data/processed/cv/verified_dec20"
COLAB = CV / "part_d_colab_20261219T135214654091Z"
sys.path.insert(0, str(ROOT / "cv"))
from evaluate_unified import load_ground_truth, crossing_frames
from mapping import pixels_to_world

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def json_new(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)

def valid_tracks(table):
    table = table[["id", "frame", "x", "y"]].copy()
    assert np.isfinite(table.to_numpy(dtype=float)).all(), "Nonfinite track rows"
    for c in ("id", "frame"):
        assert (table[c] == table[c].astype("int64")).all()
        table[c] = table[c].astype("int64")
    assert not table.duplicated(["id", "frame"]).any(), "Duplicate track identity/frame"
    return table.sort_values(["frame", "id"])

def domain(table, width, length):
    return table[(table.x >= -6.39) & (table.x < 1) &
                 (table.y >= -3.36) & (table.y <= 2.88) &
                 ((table.x < 0) | (table.x >= length) | (table.y.abs() <= width/2))]

def schedule(table, start, ticks, width, length):
    end = start + ticks * 5 - 1
    first = domain(table[table.frame.between(start, end)], width, length).drop_duplicates("id")
    first = first.assign(tick=(first.frame-start+4)//5)
    initial = first[first.tick == 0][["id", "x", "y"]].rename(columns={"x":"x_m","y":"y_m"})
    late = int((first.tick >= ticks).sum())
    arrivals = first[(first.tick > 0) & (first.tick < ticks)].copy()
    arrivals["t_s"] = arrivals.tick * .2
    arrivals = arrivals[["tick","t_s","id","x","y"]].rename(columns={"x":"x_m","y":"y_m"})
    assert len(initial)+len(arrivals)+late == len(first)
    return initial, arrivals, late

def reference(gt, start, ticks, width, length):
    end = start + 5*ticks-1
    gt = gt[gt.frame.between(start, end)]
    sample = np.minimum(start+np.arange(ticks+1)*5, end)
    queue = domain(gt, width, length)
    q = queue[queue.x < 0].groupby("frame").size().reindex(sample, fill_value=0)
    gate = np.sort(crossing_frames(gt, "id", width, exit_x=0.0))
    df = pd.DataFrame({"tick":np.arange(ticks+1), "t_s":np.arange(ticks+1)*.2,
                       "observed_queue":q.to_numpy(),
                       "observed_gate":np.searchsorted(gate, sample, side="right")})
    if length >= 1:
        exits = np.sort(crossing_frames(gt, "id", width, exit_x=1.0))
        df["observed_exit"] = np.searchsorted(exits, sample, side="right")
    else:
        df["observed_exit"] = np.nan
    return df

def make_input(attempt, rows, rec, kind, method, source, table, gt, start, ticks, mapping=None, clip_id="C05"):
    width, length = float(rec.width_m), float(rec.neck_length_m)
    key = (rec.run_id if kind == "recording" else clip_id) + "_" + method
    folder = attempt / "inputs" / key
    folder.mkdir(parents=True, exist_ok=False)
    initial, arrivals, late = schedule(table, start, ticks, width, length)
    ref = reference(gt, start, ticks, width, length)
    for filename, data in [
        ("meta.csv", pd.DataFrame([dict(width_m=width, neck_length_m=length, duration_ticks=ticks)])),
        ("initial_occupants.csv", initial), ("arrivals.csv", arrivals), ("reference.csv", ref)]:
        data.to_csv(folder/filename, index=False, mode="x")
    rows.append(dict(input_id=key, recording=rec.recording, split=rec.abm_split, kind=kind,
        method=method, width_m=width, neck_length_m=length, ticks=ticks, start_frame=start,
        end_frame=start+ticks*5-1, source_frames=ticks*5, duration_s=ticks*.2,
        initial_agents=len(initial), scheduled_arrivals=len(arrivals),
        admitted_total=len(initial)+len(arrivals), late_excluded=late,
        observed_gate_count=int(ref.observed_gate.iloc[-1]),
        observed_gate_flow=float(ref.observed_gate.iloc[-1]/(ticks*.2)),
        observed_exit_count=(int(ref.observed_exit.iloc[-1]) if length>=1 else None),
        source_path=source.relative_to(ROOT).as_posix(), source_sha256=sha(source),
        reference_source=rec.trajectory_path, reference_sha256=sha(ROOT/rec.trajectory_path),
        mapping_path=(mapping.relative_to(ROOT).as_posix() if mapping else ""),
        mapping_sha256=(sha(mapping) if mapping else ""),
        input_path=folder.relative_to(ROOT).as_posix()))

def prepare():
    protocol = json.loads((DEST/"protocol.json").read_text(encoding="utf-8-sig"))
    inventory = pd.read_csv(DEST/"recording_inventory_split.csv", keep_default_na=False)
    attempt = DEST / ("experiment_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    attempt.mkdir(exist_ok=False)
    json_new(attempt/"protocol_frozen.json", protocol)
    json_new(attempt/"inventory_receipt.json", {"inventory_sha256":sha(DEST/"recording_inventory_split.csv"),
        "model_sha256":sha(Path(__file__).with_name("bottleneck_calibratable.nlogo"))})
    rows = []
    for rec in inventory[inventory.abm_split.isin(["train","validation","test"])].itertuples():
        src = ROOT/rec.trajectory_path
        gt = valid_tracks(load_ground_truth(src))
        start, last = int(gt.frame.min()), int(gt.frame.max())
        if rec.run_id == "4D030":
            last = min(last,1529)
        ticks = min(protocol["calibration_max_ticks"], (last-start+1)//5)
        assert ticks >= protocol["min_ticks"], (rec.recording, ticks)
        make_input(attempt, rows, rec, "recording", "petrack", src, gt, gt, start, ticks)
    rec = next(inventory[inventory.run_id=="4D030"].itertuples())
    gt_src = ROOT/rec.trajectory_path
    gt = valid_tracks(load_ground_truth(gt_src,300,549))
    mapping = CV/"mapping_train_only.json"
    coeff = np.array(json.loads(mapping.read_text(encoding="utf-8-sig"))["coefficients"])
    sources = {
        "petrack":gt_src,
        "video_wholeframe":ROOT/"data/processed/cv/legacy/cv/full640_C05.csv",
        "tiles3":ROOT/"data/processed/cv/legacy/cv/tiles3_C05.csv",
        "green_hat":COLAB/"test_green_hat_stride1_tracks.csv",
        "fine_tuned_seed123":COLAB/"test_colour_B_seed123_stride1_tracks.csv"}
    for method, src in sources.items():
        if method == "petrack":
            table = gt
        else:
            table = pd.read_csv(src).rename(columns={"track_id":"id"})
            if method in ("video_wholeframe","tiles3"):
                table[["x","y"]] = pixels_to_world(table[["x_px","y_px"]].to_numpy(),coeff)
            table = valid_tracks(table)
        make_input(attempt, rows, rec, "cv_comparison", method, src, table, gt, 300, 50,
                   mapping if method != "petrack" else None)
    manifest = pd.DataFrame(rows)
    assert len(manifest)==22 and manifest.input_id.is_unique
    manifest.to_csv(attempt/"input_manifest.csv", index=False, mode="x")
    print(attempt, flush=True)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--confirm-phase3", action="store_true", required=True)
    p.parse_args()
    prepare()
