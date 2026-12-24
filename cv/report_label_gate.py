"""Write a reproducible Part B review report from the measured local CSV files."""
from pathlib import Path
import hashlib
import json

import pandas as pd

from evaluate_unified import ROOT, OUT, write_new
from select_training_crops import choose_cover


def main():
    counts=pd.read_csv(OUT/"recording_decode_counts.csv")
    fit=pd.read_csv(OUT/"mapping_fit_summary.csv").iloc[0]
    checks=pd.read_csv(OUT/"label_review_manifest.csv")
    quality=pd.read_csv(OUT/"label_quality_summary.csv")
    compact=pd.read_csv(OUT/"training_image_manifest_compact.csv")
    full=pd.read_csv(OUT/"training_image_manifest.csv")
    tiles=json.loads((OUT/"tile_selection.json").read_text())
    mapping=json.loads((OUT/"mapping_train_only.json").read_text())
    selected=choose_cover(mapping["tile_rectangles"],mapping["roi_xyxy"])
    assert sorted(tiles["selected_tile_ids"])==sorted([f"t{i:02d}" for i in selected])
    assert set(compact.image_path).issubset(set(full.image_path))
    assert len(checks)==30
    diagnostics=pd.read_csv(OUT/"mapping_diagnostics.csv")
    metrics=[]
    for (recording,split,name),g in diagnostics.groupby(["recording","split","mapping"]):
        hit=g.matches_0p5m.sum()
        metrics.append({"recording":recording,"split":split,"mapping":name,
                        "diagnostic_frames":len(g),"gt_positions":g.gt_positions.sum(),
                        "component_matches_0p5m":hit,"match_fraction":hit/g.gt_positions.sum(),
                        "mean_matched_distance_m":(g.matches_0p5m*g.mean_error_m.fillna(0)).sum()/hit if hit else None})
    write_new(pd.DataFrame(metrics),OUT/"mapping_diagnostics_summary.csv")
    rows=["# Part B — label review gate", "", "Project owner: Osam Sami.", "",
          "Status: locally generated; waiting for the owner's visual-label confirmation. No model training or external transfer has occurred.", "",
          "## Frozen recordings and actual decoding", "",
          "| Split | Recording | Decodable video frames | Usable end frame | Source samples | Full-frame JPEGs | Selected crop JPEGs |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for r in counts.itertuples():
        crop_count=len(compact.loc[compact.split.eq(r.split)&compact.form.eq("crops")])
        rows.append(f"| {r.split} | {r.recording} | {r.decodable_video_frames} | {r.usable_last_frame} | {r.sampled_images} | {r.sampled_images} | {crop_count} |")
    rows += ["",f"All {len(full)} generated images are retained; {len(compact)} are selected across the two data forms. The four geometry-selected native crops cover the fixed training ROI. The other two near-duplicate end-aligned crops remain archived. Crop box counts repeat pedestrians in overlapping tiles and are not distinct individuals.",
             "", "## Training-only mapping", "",
             f"{int(fit.pairs_used)} one-to-one training correspondences were used from {int(fit.people_in_fit_frames)} recorded positions on the fit frames. Median training fit residual: {fit.median_training_fit_residual_m:.4f} m; 95th percentile: {fit.p95_training_fit_residual_m:.4f} m.",
             f"On the fixed {int(fit.fixed_pixel_grid_points)}-point ROI comparison grid the new historical-to-training-only mapping displacement was median {fit.mapping_change_median_m:.4f} m, p95 {fit.mapping_change_p95_m:.4f} m and maximum {fit.mapping_change_max_m:.4f} m.",
             "The coefficients use only training-recording correspondences; initialization uses the existing rough camera estimate. The all-recording historical fit is retained only for comparison. Diagnostic matching against the existing reference does not constitute independent camera calibration. A separate external fixed camera calibration was not established.",
             "", "## Pseudo-label quality proxies", "",
             "| Split | PeTrack positions | Projected labels | Rejected | Boxes containing any green-component centre (%) |",
             "|---|---:|---:|---:|---:|"]
    for r in quality.itertuples():
        rows.append(f"| {r.split} | {r.petrack_positions} | {r.projected_boxes} | {r.rejected_positions} | {100*r.boxes_containing_hat_center/r.projected_boxes:.2f} |")
    rows += ["","Containment is only an alignment proxy between two noisy sources. It is not precision, recall or a hand-annotation score.", "",
             "## Visual observations","",
             "- The three locally generated review sheets contain ten source frames per recording. The low, medium and high buckets are relative to the available approach counts within each recording; the incomplete test source does not show the whole dissipation period.",
             "- Train frame 155, validation frame 130 and test frame 180: the majority of cyan boxes visually cover the hat, but some are shifted and closely packed heads have overlapping boxes.",
             "- Test frame 1005: an amber box visibly covers green-coloured non-head equipment near the top left. This illustrates false component labels; some green markers have cyan boxes but no amber box due to component segmentation failure.",
             "- Non-participant people in blue clothing are visible without PeTrack labels. The positive target is reference participants, not every visible human head. Color-ablation results cannot establish generalization beyond the marked-participant setup.",
             "- Whole-frame resizing makes head labels small. The native crop form provides greater pixel detail and is retained for comparison.",
             "- No annotations were hand-corrected, and no fit/threshold/model choice was made using test-label quality. The test recording was historically explored; this is not a blind test.",
             "", "## Owner review", "",
             "Open label_checks/index.html locally and click each image or frame link. Cyan = PeTrack pseudo-label (primary). Amber = green-hat component pseudo-label (secondary). The local images, caches and labels are ignored by Git.",
             "", "Required next gate: explicit owner confirmation of the label review. Colab notebook and local data-pack preparation follow this gate. Training, exported-model evaluation, full CPU benchmark, calibrated ABM and final reports are not done."]
    with (OUT/"part_b_report.md").open("x",encoding="utf-8") as f:f.write("\n".join(rows)+"\n")
    split=pd.read_csv(ROOT/"data/splits/recordings.csv")
    paths=set(split.video_path)|set(split.trajectory_path)|{"data/splits/recordings.csv","cv/generate_labels.py",
        "cv/select_training_crops.py","cv/test_label_geometry.py","cv/verify_labels.py","cv/mapping.py",
        "data/clips/legacy/mapping_v2.json"}
    paths|={p.relative_to(ROOT).as_posix() for p in OUT.iterdir() if p.is_file() and
           p.name in ["recording_decode_counts.csv","sampled_frames.csv","mapping_train_only.json","mapping_fit_summary.csv",
                      "mapping_diagnostics.csv","mapping_diagnostics_summary.csv","training_image_manifest.csv",
                      "training_image_manifest_compact.csv","training_data_counts.csv","training_data_counts_compact.csv",
                      "label_quality_by_frame.csv","label_quality_summary.csv","label_review_manifest.csv","tile_selection.json","part_b_report.md"]}
    write_new(pd.DataFrame([{"path":p,"bytes":(ROOT/p).stat().st_size,
                 "sha256":hashlib.sha256((ROOT/p).read_bytes()).hexdigest()} for p in sorted(paths)]),OUT/"label_provenance.csv")
    print("Wrote label gate report and provenance.",flush=True)


if __name__=="__main__":
    main()
