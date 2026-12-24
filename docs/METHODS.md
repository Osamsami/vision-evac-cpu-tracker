# Methods

## CV

1. The [recording split](../data/splits/recordings.csv) holds out entire videos. Fit the polynomial mapping with training video only.
2. Run label preparation after placing the video and trajectory files in the documented layout. The generator projects PeTrack locations into pseudo-head boxes. The local pack uses a separately supplied base weight.
3. Run the [Colab notebook](../cv/notebooks/visionevac_colab.ipynb). Validation selects the box size and configuration, with two training seeds. Export the selected seed to ONNX. On the laptop the ONNX model was converted into FP32 OpenVINO IR and checked on three validation frames.
4. The [CPU runner](../data/processed/cv/verified_dec20/part_d_laptop/dual_cpu_benchmark.py) expects the frozen ONNX and OpenVINO files at the paths in the runner and the matching parity receipt. Install and run it only after supplying the raw test recording and matching exports. The original ROI cache is local and is rebuilt from source. Saved timing summaries report the accepted repeats.

## ABM

PeTrack or vision tracks provide first-frame positions and observed, time-binned arrivals. Entrance crossings are counted at x = 0 m, with an additional downstream exit count where the reference covers it. The calibrated model uses desired speed 1.1 m/s and spacing 0.42 m. Criteria and seeds are in the [frozen calibration](../data/processed/netlogo/verified_dec20/experiment_overnight_20261219T201928916833Z/frozen_calibration.json).

The [experiment driver](../abm_netlogo/verified_dec20/run_experiments.py) consumes a prepared attempt folder with input manifests and reference CSVs. The [input builder](../abm_netlogo/verified_dec20/prepare_inputs.py) needs raw trajectories and matching CV inputs. The full input-source replay also needs the local trained export and the saved full-prefix C05 tracks. The aggregate study tables can be read without these local inputs.

The [comparison table](../data/processed/netlogo/verified_dec20/experiment_overnight_20261219T201928916833Z/source_comparison_summary.csv) separates C-window input sensitivity from held-out recording validation. The archived Mesa validation belongs to the earlier study and uses a different split and error definition.
