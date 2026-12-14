> **Correction (2026-12-14):** The old tracking results in this file (MOTA 4.78%, IDF1 28.94%, and the recall, density and flow values)
> use a wrong pixel to metre mapping and must not be cited.
> The corrected mapping is in `src/mapping.py`. `src/tracker.py` still uses the old mapping.
> The agent-based model results below are not affected, they come from PeTrack trajectories.

# VisionEvac: CPU-bound pedestrian tracking at a bottleneck

This project evaluates how far a CPU-only YOLOv8 and ByteTrack pipeline can go on top-view bottleneck video and whether its output can calibrate an agent-based model in Mesa.

## Dashboard

From the repository root, start the Gradio dashboard with `python src/dashboard.py`. It opens http://127.0.0.1:7860 in the browser. Use `--port` for another port and `--no-browser` to keep the browser closed.

The page shows the reference run, the v2 metrics of every logged run and the agent-based model. All numbers are read from the files in `results/`, so a new run appears after a restart.

## Repository layout

- `src/` contains the CPU tracker, evaluation, visualization, audit and dashboard scripts.
- `notebooks/` contains the tracking, evaluation and visualization notebooks.
- `results/` contains benchmark outputs, predictions, evaluation logs, plots and audit results.
- `data/README.md` explains how to obtain the dataset. The downloaded files belong under `Data/juelich_2021/trajectories/` and `Data/juelich_2021/videos/` and are not tracked by Git.
- `requirements.txt` lists the pinned Python packages used by the project.

## Agent-based model

The model in `src/abm_model.py` simulates every person as a Mesa agent. It is calibrated on PeTrack trajectories, not on detector output. No run with a 0.8 m wide neck is used for fitting.

1. `python src/abm_measure.py` measures flow, density and speed in all 24 trajectory files.
2. `python src/abm_calibrate.py --motivation h0` (and `h1`) fits the model. This takes 15 to 45 minutes each.
3. `python src/abm_validate.py` tests it on the held-out runs.
4. `python src/abm_experiments.py` and `python src/abm_plots.py` run the width experiment and draw the plots.

Results are in `results/abm/`. On the held-out run with a 0.8 m wide and 2 m long neck the simulated flow is 22.7% too high. Over all held-out runs the mean flow error is 13.3%. A straight line through flow and width reaches 7.9% without any simulation, so the model does not predict flow better than this simple rule yet.

## Reference results

The saved experiment log reports the following CPU run:

| Experiment | Model | Image size | CPU FPS | Inference (ms) | MOTA | MOTP (m) | IDF1 | ID switches | False positives | Misses | Density MAE (peds/m²) | Flow MAE (peds/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EXP-01-CPU-YOLOv8s-640 | YOLOv8-small | 640 | 5.77 | 173.3 | 4.78% | 0.513 | 28.94% | 10 | 417 | 2342 | 1.43 | 0.80 |
