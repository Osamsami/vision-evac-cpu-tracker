# Model card

The selected checkpoint starts from Ultralytics YOLOv8n and is fitted to 0.24 m head pseudo-boxes projected from PeTrack with the training-only mapping. The training image crops come from 4D010. Selection uses 4D020. Evaluation uses the usable prefix of 4D030.

Colour augmentation was tested on training seeds 42 and 123. On original-colour sampled frames, the validation/test position F1 values were 93.88%/93.10% and 93.91%/93.74%, respectively. Seed 123 was deployed. The frozen checkpoint SHA-256 is 527a672c209d6678ffb6e0e197a1547e6ff834dded3e3df4929de5e466681215. [Saved results](../data/processed/cv/verified_dec20/part_d_colab_20261219T135214654091Z/detection_metrics.csv) · [Deployment config](../data/processed/cv/verified_dec20/part_d_colab_20261219T135214654091Z/deployment/deployment_config.json)

The base model declares AGPL-3.0. Source data come from the Jülich bottleneck experiment. The fine-tuned checkpoint and exports are kept local pending confirmation of publication terms. The project has no selected licence.
