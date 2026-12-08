# VisionEvac: CPU-bound pedestrian tracking at a bottleneck

This project evaluates how far a CPU-only YOLOv8 and ByteTrack pipeline can go on top-view bottleneck video and whether its output can calibrate an agent-based model in Mesa.

## Dashboard

From the repository root, launch the Gradio dashboard with python src/dashboard.py.

## Repository layout

- `src/` contains the CPU tracker, evaluation, visualization, audit and dashboard scripts.
- `notebooks/` contains the tracking, evaluation and visualization notebooks.
- `results/` contains benchmark outputs, predictions, evaluation logs, plots and audit results.
- `data/README.md` explains how to obtain the dataset. The downloaded files belong under `Data/juelich_2021/trajectories/` and `Data/juelich_2021/videos/` and are not tracked by Git.
- `requirements.txt` lists the pinned Python packages used by the project.

## Reference results

The saved experiment log reports the following CPU run:

| Experiment | Model | Image size | CPU FPS | Inference (ms) | MOTA | MOTP (m) | IDF1 | ID switches | False positives | Misses | Density MAE (peds/m²) | Flow MAE (peds/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EXP-01-CPU-YOLOv8s-640 | YOLOv8-small | 640 | 5.77 | 173.3 | 4.78% | 0.513 | 28.94% | 10 | 417 | 2342 | 1.43 | 0.80 |
