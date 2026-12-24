# Mesa study archive

The tables and figures here were moved from the original Mesa run at Git commit 145cbf6. They retain their original bytes. The held-out summary is a separate calculation from validation.csv.

Use Python 3.12 from the repository root. Put the source PeTrack trajectories in data/raw/juelich_2021/trajectories/. Each motivation uses its archived parameters until its new calibration is written. Fresh measurements, fitting and width results go to reproduced/. The plotting command uses reproduced tables when available, falls back to the archived tables and saves figures under reproduced/plots/.

~~~powershell
python -m abm_mesa.abm_measure
python -m abm_mesa.abm_calibrate --motivation h0
python -m abm_mesa.abm_calibrate --motivation h1
python -m abm_mesa.abm_validate
python -m abm_mesa.abm_experiments
python -m abm_mesa.abm_plots
~~~

Validation and width sweeps run the full experiment grids. The publication smoke test exercises their individual runs and preserves the saved outputs.
