# Limitations

- Three local videos cover one overhead camera configuration and green-hat participants. The colour tracker requires those markers.
- PeTrack provides positions. Head boxes for fine-tuning and box AP are pseudo-labels with projected sizes. Position F1 and head-box AP measure different things.
- The test video was partial and had been explored before the recording-level split. It is held out for model selection in this experiment.
- Two training seeds were evaluated. The laptop deployment uses seed 123. Baseline trackers use different confidence thresholds from the fine-tuned tracker.
- CPU throughput was measured on one laptop. Cached full-prefix processing and live decoding are reported separately. Both measured settings were below the source frame rate.
- NetLogo predictions are conditional on scheduled arrivals. The width-only baseline had lower held-out entrance-flow error. Five C windows include training and validation recordings, so report the source comparison as sensitivity.
- Old scores and overlays made with the initial projection remain historical evidence. Use the corrected tables for comparisons.
