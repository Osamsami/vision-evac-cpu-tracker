# Superseded result register — 19 December 2026

Project owner: Osam Sami.

This is a provenance notice, not a performance table. The listed source files
are preserved without changes. The replacement is `baseline_0p5.csv` (per
clip) and `baseline_summary.csv` (separate C and W descriptive summaries).
They are derived by `cv/evaluate_unified.py` using the stored corrected
trajectories, a training-recording approach rectangle, and a single 0.50 m
gate for both position and MOT association. It counts the inclusive source
frame interval, even when no predictions exist.

## Invalidated original values

The original EXP-01 and 416 comparison used the incorrect pixel projection
and/or an incompatible evaluation interval/gate. These values are invalid
as accuracy evidence: MOTA 4.78% and -6.63%; MOTP 0.513 m and 0.449 m;
IDF1 28.94% and 5.26%; ID switches 10 and 32; false positives 417 and 268;
misses 2342 and 2611; corridor recall 19.46% and 4.36%; density MAE 1.43 and
1.92 people/m2; flow MAE 0.8 and 4.5 people/s. Original mean observed and
predicted density/flow values in those rows are likewise superseded (see
the exact original cells in the archived CSVs). Their timing values
5.77/10.72 FPS and 173.3/93.2 ms describe older experiments, not a verified
end-to-end laptop comparison.

| Source | Status |
|---|---|
| `data/processed/cv/legacy/experiment_logs.csv` EXP-01 | Original metrics invalidated; preserve row |
| `data/processed/cv/legacy/runs.csv` RUN-001 to RUN-004 | Original and pre-correction results invalidated; preserve rows |
| `data/processed/cv/legacy/runs.csv` RUN-005 onward | Corrected mapping but mixed 1.0 m/0.5 m and incomplete-frame MOT rules; superseded by the unified baseline |
| `data/processed/cv/legacy/cv/comparison.csv` | Primary 1.0 m detection figures and old MOT metrics superseded |
| `data/processed/cv/legacy/audit/small_416_vs_640_comparison.csv` | Invalid original model comparison; preserve |
| `data/processed/cv/legacy/audit/AUDIT.md` | Has a correction notice; old values and projection figures are not valid claims |
| `data/processed/cv/legacy/audit/approach_zone_frames/`, `data/processed/cv/legacy/plots/` | Historical figures, not current evidence |
| `data/processed/cv/legacy/predictions_best.csv` and `audit/small_416_predictions.csv` | Original projected coordinates; do not use as metric reference |
| `data/processed/cv/legacy/model_comparison_grid.csv`, all existing `speed.csv` logs | Historical detector timings/configuration counts, not end-to-end speed or verified detection recall |
| `data/processed/cv/cv_comparison_summary.csv` | Historical W-window position/input summary, not the full new tracking baseline |
| `data/processed/netlogo/netlogo_comparison_summary.csv` | Historical uncalibrated simulation; valid only as a sensitivity observation |
| `cv/notebooks/01_tracking_experiments.ipynb`, `02_evaluation_metrics.ipynb`, `03_visualizations.ipynb` | Cleared stale outputs and replaced legacy analysis with verified CSV readers |
| `cv/eval_harness.py`, `cv/evaluation.py` | Retired separate gate, hardcoded expected results and old evaluation routines |
| `cv/audit_task_d.py`, `cv/run_log.py`, `cv/build_notebooks.py` | Retired old audit/logger; notebook builder now produces verified readers |
| `README.md`, `data/README.md`, `cv/research_protocol.md`, `data/WORKSPACE-INVENTORY.md` | Explicit historical/superseded labels |
| Historical `progress.md` in Git | Historical correction notice and stale reference values; not present as a current worktree file |
| Project paper/slides | Not found in this repository |

Scripts which made historical plots and mapping audits must not be used to
recreate or overwrite old evidence. The historical logs above are retained
for provenance, not replaced or edited. New figures must read the verified
CSV files.

## Interpretation

The baseline re-scores existing predictions only; it does not retrain or
rerun model inference. The underlying mapping was fitted using all three
recordings; the test recording was explored previously; C and W intervals
overlap. There is no independent or blind domain-generalization claim. The
new CPU timing and calibrated simulation remain not done at Part A.
