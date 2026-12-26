# VisionEvac: Vision-Calibrated Crowd Evacuation and Bottleneck Simulation

We tested whether better pedestrian tracking from overhead video produces better predictions of flow through a bottleneck. The project follows the pipeline from CPU detection and tracking to two agent-based models.

**Osam Sami (FA23-BAI-056)** and **Muhammad Haris Khan (FA23-BAI-022)**, BS Artificial Intelligence, COMSATS University Islamabad, Wah Campus.

[Project demo](#project-demo) · [Where we started](#where-we-started) · [Evaluation fix](#evaluation-fix) · [Fine-tuning](#fine-tuning) · [CPU benchmarks](#cpu-benchmarks) · [Mesa model](#mesa-model) · [NetLogo model](#netlogo-model) · [Final results](#final-results) · [Limitations](#limitations) · [Future work](#future-work) · [Dataset and split](#dataset-and-split) · [Setup](#setup-and-reproduce)

## Project demo

C01 is a ten-second clip from the training recording. The overhead frame shows the green hats and fitted entrance line used to check the pixel-to-metre mapping.

![Original C01 overhead frame with the corrected entrance mapping](legacy/clips/mapping_check_v2/C01_frame424.jpg)

The saved NetLogo replay compares three inputs at the same geometry, movement settings, and seed 11. The panels show pretrained tracks, fine-tuned tracks, and PeTrack reference positions.

![Animated preview of the original C01 NetLogo replay](docs/assets/original/netlogo-c01-replay.gif)

This GIF shows a saved simulation replay. The full video and local HTML preview are outside the public checkout.

## Where we started

The first question was whether CPU-only YOLOv8 and ByteTrack could produce trajectories good enough to calibrate Mesa. We tested YOLOv8 nano and small at 416 and 640 pixels. Nano at 416 produced no tracks. The audit recorded 61 detections in the diagnostic run, all below ByteTrack's 0.25 new-track threshold. Small at 640 carried forward to the first full run because it produced the most detections and the most unique tracks in that grid. [Original question](https://github.com/Osamsami/vision-evac-cpu-tracker/blob/824b07c/README.md) · [Benchmark grid](data/processed/cv/legacy/model_comparison_grid.csv) · [Audit](legacy/results/audit/AUDIT.md)

## Evaluation fix

> **Correction to the [Lab 09 paper](https://github.com/Osamsami/CV-labs/tree/main/Lab09/Abstract-Intro-CFC-Paper).** Withdraw the original spatial comparisons at both input sizes. The historical linear conversion used 272 px/m and image origin (2035, 625). The cubic map crosses x = 0 near row 1090 at column 2035. The separate 4D010-only fit crosses near 1092. [Projection code](cv/mapping.py) · [Historical comparison](legacy/results/audit/small_416_vs_640_comparison.csv) · [Limitations](docs/LIMITATIONS.md)

The original pixel mapping placed the bottleneck entrance at image row 625 instead of about 1090. This made the early MOTA of 4.78% and IDF1 of 28.94% invalid. We fitted a corrected polynomial projection and rescored the saved detections. The corrected full-frame run had zero approach recall across all 250 C01 frames at the 0.50 m gate. Tiling helped, and the colour tracker recovered many of the marked heads. The methods were later evaluated at a shared 0.50 m matching distance, counting frames with no predictions and keeping C01–C05 separate from the W windows. The fine-tuning pipeline fitted its projection using the training recording only. [Mapping fix](https://github.com/Osamsami/vision-evac-cpu-tracker/pull/35) · [Withdrawn results](data/processed/cv/legacy/SUPERSEDED.md) · [Unified baseline](data/processed/cv/verified_dec20/baseline_0p5.csv) · [Training mapping](data/processed/cv/verified_dec20/mapping_fit_summary.csv)

## Fine-tuning

We projected PeTrack positions into 0.19 m and 0.24 m pseudo-head boxes and used the validation recording to select the box size and training configuration. Colour augmentation with 0.24 m boxes was selected. We evaluated two training seeds and used seed 123 for the frozen deployment. The pretrained models missed many heads on this camera view. The fine-tuned detector improved on those models, while the colour tracker remained strongest on the marked, original-colour samples. [Box comparison](data/processed/cv/verified_dec20/part_d_colab_20261219T135214654091Z/box_size_validation_comparison.csv) · [Validation rankings](data/processed/cv/verified_dec20/part_d_colab_20261219T135214654091Z/validation_rankings.csv) · [Model card](docs/MODEL_CARD.md)

The table uses original-colour sampled frames and one-to-one matching at 0.50 m. Detection F1 uses positions. Head-box AP uses pseudo-label boxes. [Saved detection CSV](data/processed/cv/verified_dec20/part_d_colab_20261219T135214654091Z/detection_metrics.csv)

| Detector | Validation F1 (%) | Test F1 (%) |
| --- | --- | --- |
| COCO YOLOv8s | 8.74 | 12.17 |
| Wesjos nano | 33.87 | 30.88 |
| Wesjos small | 66.0 | 57.29 |
| TinyLens | 35.55 | 29.08 |
| Green-hat tracking | 95.86 | 95.1 |
| Fine-tuned, seed 123 | 93.91 | 93.74 |
| Fine-tuned, seed 42 | 93.88 | 93.1 |

These plots are the original graphics exported with the saved fine-tuning run. The first shows test-set position F1. The second shows test-set IDF1 by detection stride.

![Original held-out detection comparison from the fine-tuning run](docs/assets/original/heldout_detection_comparison.png)
![Original held-out IDF1 comparison by detector and stride](docs/assets/original/heldout_tracking_comparison.png)

## CPU benchmarks

We exported the frozen model to ONNX and converted it to OpenVINO for CPU inference. Each backend produced and scored its own tracks. We timed three detection strides, reporting full-pipeline throughput from the cached crop and a separate live-decode test. Detection every third source frame reached the highest throughput in the cache test. Both backends stayed below the 25 FPS video rate. [Export record](data/processed/cv/verified_dec20/part_d_colab_20261219T135214654091Z/deployment/export_status.csv) · [OpenVINO parity](data/processed/cv/verified_dec20/part_d_laptop/parity_20261219T163401400666Z/parity.csv)

The detector uses the frozen seed 123, 640-pixel input and four tiles on an Intel Core i5-8250U. Both backends ran inference and tracking and were evaluated separately. These timings start from a lossless ROI cache and include tracking and CSV output. The real-time factor divides output FPS by 25. SD is the sample standard deviation across repeats. [Timings](data/processed/cv/verified_dec20/laptop_results/laptop_summary.csv) · [Accuracy](data/processed/cv/verified_dec20/laptop_results/laptop_accuracy_summary.csv) · [Background CPU load per repeat](data/processed/cv/verified_dec20/laptop_results/laptop_repeat_timings.csv)

| Backend | Stride | Repeats | Cached output FPS, mean ± SD | Real-time factor | IDF1 (%) | MOTA (%) |
| --- | --- | --- | --- | --- | --- | --- |
| ONNX Runtime | 1 | 2 | 2.69 ± 0.32 | 0.108 | 84.66 | 91.35 |
| ONNX Runtime | 2 | 3 | 5.92 ± 0.17 | 0.237 | 85.03 | 91.99 |
| ONNX Runtime | 3 | 3 | 9.05 ± 0.03 | 0.362 | 83.74 | 92.65 |
| OpenVINO | 1 | 2 | 3.48 ± 0.02 | 0.139 | 84.66 | 91.35 |
| OpenVINO | 2 | 3 | 6.90 ± 0.33 | 0.276 | 85.03 | 91.99 |
| OpenVINO | 3 | 3 | 10.29 ± 0.49 | 0.412 | 83.74 | 92.65 |

**Real-time laptop performance has not been established.** The cache omits original video decoding. Each live figure below comes from a single run per backend.

In a separate 300-frame live-decode test, stride 1 ran at 2.87 FPS on ONNX Runtime and 3.37 FPS on OpenVINO. [Live-decode CSV](data/processed/cv/verified_dec20/laptop_results/live_decode_timing.csv)

## Mesa model

Mesa was the first simulator in the project history. It used the recorded first positions and first-seen arrival frames from PeTrack. The model fitted flow, crossing time, density and speeds, then tested recordings held out from fitting. A narrow-width run jammed under the first waiting rule. The rule was revised after inspection of those runs, so this was a partially explored test set. On six held-out recordings, mean absolute percentage flow error was **13.3%** for Mesa and **7.9%** for the straight-line width baseline. All six original scripts and every saved table and figure are kept. [Mesa model](https://github.com/Osamsami/vision-evac-cpu-tracker/pull/32) · [Width sweep](https://github.com/Osamsami/vision-evac-cpu-tracker/pull/33) · [Mesa results](results/abm_mesa/held_out_flow_summary.csv) · [Reproduce Mesa](results/abm_mesa/README.md)

The original Mesa validation plot compares observed crossings and individual simulation seeds on the held-out 0.8 m recording.

![Original Mesa validation trajectories for the 0.8 m recording](results/abm_mesa/plots/validation_w080.png)

## NetLogo model

The initial NetLogo runs compared input sources on five ten-second windows with a fixed, uncalibrated model. In W01 the recording showed 17 exits. The model produced 63 with green-hat input and 60 with PeTrack input. That pointed to a movement model problem even when the arrivals and starts came from the reference.

The later NetLogo study used a recording-level split and chose parameters on training and validation recordings. It saved 200 training runs, 40 validation runs, 25 test runs and 125 input-source runs. NetLogo received positions and scheduled arrivals, then simulated queue length and crossings. On five held-out recordings, entrance-flow mean absolute error was **1.136 people/s** for the model and **0.446 people/s** for the training-fitted width-only rule. The input-source runs are sensitivity tests and include training and validation windows. [Initial window results](legacy/results/netlogo_w_windows.csv) · [Run counts](data/processed/netlogo/verified_dec20/experiment_overnight_20261219T201928916833Z/completed.json) · [Frozen calibration](data/processed/netlogo/verified_dec20/experiment_overnight_20261219T201928916833Z/frozen_calibration.json) · [Held-out results](data/processed/netlogo/verified_dec20/experiment_overnight_20261219T201928916833Z/baseline_comparison.csv) · [Input-source results](data/processed/netlogo/verified_dec20/experiment_overnight_20261219T201928916833Z/source_comparison_summary.csv)

## Final results

Better tracking improved detection and made higher-quality starting positions available to the simulator. In the five test recordings NetLogo underestimated entrance flow each time. The early W01 exit overprediction measures a different event and experiment. Both simulators' respective width-only baselines had lower held-out flow error. The Mesa and NetLogo results have different splits and error units, so their headline errors cannot be compared directly. The CSVs and the full [result tables](docs/RESULTS.md) show the test definitions and measured values.

~~~mermaid
flowchart TD
    A["Overhead video"] --> B["Detection and tracking"]
    B --> C["Positions and arrivals"]
    D["PeTrack reference"] --> C
    C --> E["Mesa or NetLogo"]
    E --> F["Queue and crossing error"]
    D --> F
~~~

## Limitations

The study uses one camera configuration with green-hat participants. Head boxes for training and AP are pseudo-labels. The test video uses its available prefix and had been explored earlier. Baseline trackers used different confidence settings, and the CPU deployment used one seed on one laptop. Both models depend on the supplied starts and arrivals. The C-window comparisons include overlapping study roles, so they do not establish out-of-domain generalization. [Full limitations](docs/LIMITATIONS.md)

## Future work

Evaluate on a new, untouched recording and add manually labelled heads. Compare backends using the same detection and association settings, with live decoding timed separately. Test walking-speed and spacing rules on additional geometries and keep the width-only comparison. Replay or an accurate headcount alone cannot validate emergency evacuation predictions.

## Dataset and split

**Bottleneck experiments with varying motivation levels**, Pedestrian Dynamics Data Archive, Forschungszentrum Jülich. [Official data page](https://ped.fz-juelich.de/da/2021bottleneck) · [Dataset DOI](https://doi.org/10.34735/ped.2021.9) · [Experiment guidance](https://doi.org/10.17815/CD.2023.141)

Raw data are kept out of this repository. From the official page, download the top-view GoPro Hero 7 #1 videos and the TXT trajectories. Put the three recordings and 24 PeTrack files from the inventory under the following paths.

~~~
data/raw/juelich_2021/videos/
data/raw/juelich_2021/trajectories/
~~~

| Split | CV recording | ABM recordings |
| --- | --- | --- |
| train | 4D010_w120_l200_h0 | 8 |
| validation | 4D020_w120_l200_h1 | 4 |
| test | 4D030_w080_l200_h0 | 5 |

The ABM inventory contains 24 recordings. Seven with special motivation suffixes were excluded: 4D220, 4D230, 4D240, 4D251, 4D290, 4D291 and 4D310. Their conditions differ from the ordinary trials. The inventory records the split and reason for exclusion. [CV split](data/splits/recordings.csv) · [ABM inventory](data/processed/netlogo/verified_dec20/recording_inventory_split.csv)

## Setup and reproduce

Check the published numbers offline first with `python verify_results.py` from this directory (standard library only). The check uses F1 counts, individual CPU repeats, one live run per backend, split manifests and per-seed flow records. The 40 validation runs are recorded in completed.json. Their individual rows are absent from this snapshot. The check does not rerun training or simulation.

Use Python 3.12. Mesa dependencies are in [requirements.txt](requirements.txt). NetLogo uses version 7.0.4 and its CSV extension. From the repository root, run:

~~~powershell
python -m pip install -r requirements.txt
python -m unittest discover -s cv -p "test_evaluate_unified.py"
python -m unittest discover -s cv -p "test_label_geometry.py"
~~~

This repository includes the [training notebook](cv/notebooks/visionevac_colab.ipynb), the [Mesa code](abm_mesa/), the [NetLogo code](abm_netlogo/verified_dec20/), and the [first notebooks, Gradio dashboard, and audit](legacy/). [Methods and inputs](docs/METHODS.md) describe which runs need local weights and source data. The fine-tuned model weights and real-footage demo stay local while redistribution terms are confirmed.

## Licences and citation

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) and [Wesjos head detectors](https://huggingface.co/wesjos/YOLO-head-detection) declare AGPL-3.0 terms.
- [TinyLens](https://huggingface.co/tinylens/head-detector-base) declares Apache-2.0.
- [ByteTrack](https://github.com/ifzhang/ByteTrack), [PeTrack CroMa](https://doi.org/10.5281/zenodo.6320753), [NetLogo](https://github.com/NetLogo/NetLogo) and [OpenVINO](https://github.com/openvinotoolkit/openvino) retain their own terms.
- The official dataset is linked above. The archive wiki displays CC BY 4.0 for wiki content. Terms for redistributing downloadable recordings and trajectories are unconfirmed.
- A licence for this project has yet to be selected.

Osam Sami and Muhammad Haris Khan. *VisionEvac: Vision-Calibrated Crowd Evacuation and Bottleneck Simulation*. COMSATS University Islamabad, Wah Campus. [CITATION.cff](CITATION.cff)
