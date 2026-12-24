"""Verify the saved baseline, result identities, units and matching invariants."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from evaluate_unified import ROOT, OUT, METHODS, MATCH_DISTANCE_M, summarise_baseline, write_new


def verify():
    table = pd.read_csv(OUT / "baseline_0p5.csv")
    summary = pd.read_csv(OUT / "baseline_summary.csv")
    expected = {(f"{kind}{i:02}", method) for kind in ("C", "W") for i in range(1, 6) for method in METHODS}
    assert set(zip(table.clip_id, table.method)) == expected and len(table) == len(expected)
    assert table.frames_evaluated.eq(table.end_frame - table.start_frame + 1).all()
    assert table.frames_evaluated.eq(250).all()
    assert table.match_distance_m.eq(MATCH_DISTANCE_M).all()
    assert (table.detection_matches <= table.gt_observations).all()
    assert (table.detection_matches <= table.pred_observations).all()
    assert (table.mot_matches + table.mot_misses == table.gt_observations).all()
    assert (table.mot_matches + table.mot_false_positives == table.pred_observations).all()
    for metric, numerator, denom in (("recall", "detection_matches", "gt_observations"),
                                     ("precision", "detection_matches", "pred_observations")):
        expected_value = table[numerator].div(table[denom].replace(0, np.nan))
        np.testing.assert_allclose(table[metric], expected_value, equal_nan=True)
    expected_mota = 1 - (table.mot_misses + table.mot_false_positives + table.id_switches) / table.gt_observations
    np.testing.assert_allclose(table.mota, expected_mota)
    assert table.motp_m.dropna().between(0, MATCH_DISTANCE_M).all()
    assert table.idf1.dropna().between(0, 1).all()
    assert table.loc[table.pred_observations.eq(0), "precision"].isna().all()
    assert table.loc[table.mot_matches.eq(0), "motp_m"].isna().all()
    regenerated = summarise_baseline(table)
    pd.testing.assert_frame_equal(summary, regenerated, check_dtype=False, atol=1e-12)
    # The old W detection scorer had the same ROI and 0.5 m gate.
    old = pd.read_csv(ROOT / "data/processed/cv/cv_comparison_summary.csv")
    merged = table.merge(old, on=["clip_id", "method"])
    assert len(merged) == 15
    np.testing.assert_allclose(merged.recall * 100, merged.recall_pct, atol=0.0051)
    for p in (ROOT / "cv/notebooks").glob("*.ipynb"):
        nb = json.loads(p.read_text(encoding="utf-8"))
        assert all(not cell.get("outputs") for cell in nb["cells"])
    provenance_path = OUT / "baseline_provenance.csv"
    if provenance_path.exists():
        for row in pd.read_csv(provenance_path).itertuples():
            path = ROOT / row.path
            assert path.stat().st_size == row.bytes
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row.sha256, row.path
    print("Verified 30 unique baseline rows, 7500 method-frame evaluations, fixed gate, matching counts, fractions, MOTA, summary, W recall agreement and cleared notebook outputs.")
    return table


def provenance(table):
    paths = set(table.predictions_path) | set(table.reference_path) | {
        "data/clips/clips_manifest.csv", "data/clips/legacy/clips_manifest.csv",
        "data/clips/legacy/mapping_v2.json", "cv/evaluate_unified.py", "cv/test_evaluate_unified.py",
        "data/processed/cv/verified_dec20/baseline_0p5.csv",
        "data/processed/cv/verified_dec20/baseline_summary.csv",
    }
    return pd.DataFrame([{"path": p, "bytes": (ROOT / p).stat().st_size,
                          "sha256": hashlib.sha256((ROOT / p).read_bytes()).hexdigest()}
                         for p in sorted(paths)])


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--provenance", type=Path)
    args = cli.parse_args()
    result = verify()
    if args.provenance:
        write_new(provenance(result), args.provenance)
