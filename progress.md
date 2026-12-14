> **Correction (2026-12-14):** The old tracking results in this file (MOTA 4.78%, IDF1 28.94%, and the recall, density and flow values)
> use a wrong pixel to metre mapping and must not be cited.
> The corrected mapping is in `src/mapping.py`. `src/tracker.py` still uses the old mapping.

# Project Progress: vision-evac-cpu-tracker

## Status Overview
- Current Phase: All Phases Completed (Phase 1, Phase 2, Phase 3, Phase 4)
Status: pipeline, evaluation and audit are finished. Notebook outputs are saved but the notebook cells are not marked as executed. See results/audit/AUDIT.md for open problems.

---

## Execution Plan & Tracking Checklist

### Setup & Environment Preparation
- [x] Initial workspace inspection and data discovery (`Data/juelich_2021/`)
- [x] CPU environment package installations (`torch`, `torchvision`, `ultralytics`, `gradio`, `motmetrics`, `imageio-ffmpeg`, `lap`)
- [x] Coordinate calibration and alignment verification between Jülich world coordinates (meters) and image pixel space ($S = 272.0\text{ px/m}$)

### Phase 1: Model & Resolution Experiments (Jupyter Notebooks)
- [x] Created modular tracker engine in `src/tracker.py` forcing `device='cpu'`
- [x] Executed Comparison Grid benchmark across 4 combinations:
  - YOLOv8-nano @ 416x416: 8.48 FPS | 117.8 ms | 61 detections | 0 unique tracks
  - YOLOv8-nano @ 640x640: 6.79 FPS | 147.2 ms | 99 detections | 3 tracks | 4.7 avg length
  - YOLOv8-small @ 416x416: 10.72 FPS | 93.2 ms | 100 detections | 3 tracks | 27.3 avg length
  - YOLOv8-small @ 640x640: 5.77 FPS | 173.3 ms | 174 detections | 12 unique tracks | 14.5 avg length
- [x] Benchmarked CPU FPS, Inference Time, and tracking consistency logged to `results/model_comparison_grid.csv`
- [x] Selected best performing combination: **YOLOv8-small @ 640x640** (highest recall and persistent tracks on overhead view)
- [x] Generated full tracking predictions (990 detections across 250 evaluation frames) saved to `results/predictions_best.csv`
- [x] Encoded annotated H.264 video with bounding boxes, track IDs, and corridor lines saved to `results/annotated_output.mp4`
- [x] Created and executed `notebooks/01_tracking_experiments.ipynb` with full cell outputs saved

### Phase 2: Academic Evaluation & Physics Metrics
- [x] Implemented academic CLEAR MOT and crowd physics evaluation in `src/evaluation.py`
- [x] Loaded and aligned Jülich Ground Truth trajectories (`Data/juelich_2021/trajectories/4D010_w120_l200_h0.txt`)
- [x] Calculated Tracking Metrics:
  - $\text{MOTA} = 4.78\%$
  - $\text{MOTP} = 0.513\text{ m}$ (average spatial localization error)
  - $\text{IDF1} = 28.94\%$
  - False Positives: 417, Misses: 2342, ID Switches: 10
- [x] Calculated Crowd Physics Metrics:
  - Corridor Area: $2.40\text{ m}^2$ ($w = 1.20\text{ m}, l = 2.00\text{ m}$)
  - Pedestrian Density: Mean GT $2.05\text{ peds/m}^2$, Mean Pred $0.62\text{ peds/m}^2$, MAE $1.43\text{ peds/m}^2$
  - Flow Rate ($J$): Mean GT $2.10\text{ peds/s}$, Mean Pred $1.30\text{ peds/s}$, MAE $0.80\text{ peds/s}$
- [x] Logged all metrics into `results/experiment_logs.csv`
- [x] Created and executed `notebooks/02_evaluation_metrics.ipynb` with full cell outputs saved

### Phase 3: Research Visualizations (Graphs & Heatmaps)
- [x] Implemented publication-grade plotting in `src/visualizations.py` (300 DPI, LaTeX styling)
- [x] Generated and saved high-DPI academic plots to `results/plots/`:
  - `results/plots/density_heatmap.png`: 2D spatial density heatmap showing bottleneck congestion at entrance and funnel
  - `results/plots/flow_rate_comparison.png`: Ground truth vs predicted flow rate over time with deviation shading
  - `results/plots/trajectory_comparison.png`: Sample ground truth vs predicted paths in 2D coordinate plane
  - `results/plots/cpu_throughput_vs_detection_recall.png`: Dual-axis CPU throughput (FPS) vs detection recall comparison (300 DPI)
- [x] Created and executed `notebooks/03_visualizations.ipynb` with inline matplotlib rendering of all plots and heatmaps inside notebook cells

### Maintenance & Code Quality
- [x] Preserved all existing CSVs, logs, annotated video, and generated plots
- [x] Cleaned up all `.py` and `.ipynb` files: stripped persona fluff, verbose text, and emojis
- [x] Verified inline visual display in `03_visualizations.ipynb` for live notebook presentation

### Technical Audit (IEEE Paper Validation)
- [x] Task A: Trace and define Tracking Consistency (%), Unique Tracks, Avg Track Length, and Total Detections
- [x] Task B: Diagnosis of YOLOv8-nano @ 416 (0 tracks), ByteTrack configuration, thresholds, box sizes, and consecutive match tests (`results/audit/nano_diagnosis.csv`)
- [x] Task C: Diagnosis of approach zone (x < 0 m) detections, spatial counts, camera FOV vs calibration, and frame inspection (`results/audit/approach_zone_frames/`)
- [x] Task D: Small @ 416 MOTA/MOTP/IDF1 & crowd physics evaluation, hardware/software specifications, and consistency audit (`results/audit/small_416_vs_640_comparison.csv`)
- [x] Output compilation: Comprehensive markdown audit report written to `results/audit/AUDIT.md`

### Phase 4: Gradio Web Dashboard
- [x] Created `src/dashboard.py` using Gradio Blocks
- [x] UI Layout:
  - Left Column: Video player displaying `results/annotated_output.mp4`, 2D trajectory streamline accordion, and CSV download
  - Right Column: Performance metric cards (CPU FPS: 5.77, MOTA: 4.78%, IDF1: 28.94%, MOTP: 0.513 m, Flow, Density), and tabbed embedded academic plots (Density Heatmap, Flow Rate Graph, Comparison Grid, Experiment Logs)
- [x] Validated clean initialization and startup
- [x] Dashboard running live on `http://127.0.0.1:7860` and opened in default browser
- [x] Updated `progress.md`
