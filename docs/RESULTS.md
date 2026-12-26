# Results

## Detection

The table uses original-colour sampled frames and one-to-one matching at 0.50 m. Detection F1 uses positions. Head-box AP uses pseudo-label boxes. [Saved detection CSV](../data/processed/cv/verified_dec20/part_d_colab_20261219T135214654091Z/detection_metrics.csv)

| Detector | Validation F1 (%) | Test F1 (%) |
| --- | --- | --- |
| COCO YOLOv8s | 8.74 | 12.17 |
| Wesjos nano | 33.87 | 30.88 |
| Wesjos small | 66.0 | 57.29 |
| TinyLens | 35.55 | 29.08 |
| Green-hat tracking | 95.86 | 95.1 |
| Fine-tuned, seed 123 | 93.91 | 93.74 |
| Fine-tuned, seed 42 | 93.88 | 93.1 |

## CPU tracking and throughput

The detector uses the frozen seed 123, 640-pixel input and four tiles on an Intel Core i5-8250U. Both backends ran inference and tracking and were evaluated separately. These timings start from a lossless ROI cache and include tracking and CSV output. The real-time factor divides output FPS by 25. SD is the sample standard deviation across repeats. [Timings](../data/processed/cv/verified_dec20/laptop_results/laptop_summary.csv) · [Accuracy](../data/processed/cv/verified_dec20/laptop_results/laptop_accuracy_summary.csv) · [Background CPU load per repeat](../data/processed/cv/verified_dec20/laptop_results/laptop_repeat_timings.csv)

| Backend | Stride | Repeats | Cached output FPS, mean ± SD | Real-time factor | IDF1 (%) | MOTA (%) |
| --- | --- | --- | --- | --- | --- | --- |
| ONNX Runtime | 1 | 2 | 2.69 ± 0.32 | 0.108 | 84.66 | 91.35 |
| ONNX Runtime | 2 | 3 | 5.92 ± 0.17 | 0.237 | 85.03 | 91.99 |
| ONNX Runtime | 3 | 3 | 9.05 ± 0.03 | 0.362 | 83.74 | 92.65 |
| OpenVINO | 1 | 2 | 3.48 ± 0.02 | 0.139 | 84.66 | 91.35 |
| OpenVINO | 2 | 3 | 6.90 ± 0.33 | 0.276 | 85.03 | 91.99 |
| OpenVINO | 3 | 3 | 10.29 ± 0.49 | 0.412 | 83.74 | 92.65 |

In a separate 300-frame live-decode test, stride 1 ran at 2.87 FPS on ONNX Runtime and 3.37 FPS on OpenVINO. [Live-decode CSV](../data/processed/cv/verified_dec20/laptop_results/live_decode_timing.csv)

## Simulation

NetLogo is driven by recorded initial positions and arrivals. The baseline fits Q = k × w on training runs. The two studies below use different splits and error definitions. [NetLogo test](../data/processed/netlogo/verified_dec20/experiment_overnight_20261219T201928916833Z/baseline_comparison.csv) · [Mesa archive](../results/abm_mesa/held_out_flow_summary.csv)

| Study | Model error | Width-only baseline | Metric |
| --- | --- | --- | --- |
| NetLogo, five held-out recordings | 1.136 | 0.446 | Entrance flow MAE of seed means (people/s) |
| Earlier Mesa, six held-out recordings | 13.3% | 7.9% | Mean absolute percentage flow error |

The C01 comparison is from the training recording and measures entrance crossings. [All source comparisons](../data/processed/netlogo/verified_dec20/experiment_overnight_20261219T201928916833Z/source_comparison_summary.csv)

| C01 input | Initial agents | Scheduled arrivals | Observed crossings | Simulated mean crossings |
| --- | --- | --- | --- | --- |
| fine_tuned_seed123 | 118 | 86 | 19 | 45.8 |
| green_hat | 104 | 18 | 19 | 44.6 |
| petrack | 111 | 3 | 19 | 43.2 |
| tiles3 | 12 | 60 | 19 | 31.6 |
| video_wholeframe | 0 | 0 | 19 | 0.0 |
