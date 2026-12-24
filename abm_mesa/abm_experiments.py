"""Simulate the same crowd at different neck widths and lengths.

Usage:
    python -m abm_mesa.abm_experiments

Every simulation starts with the 136 people of run 4D010 at their real first positions, so only the geometry,
the parameter set (h0 normal, h1 hurried) and the random seed change. Writes results/abm_mesa/reproduced/width_experiment.csv.
"""

from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Tuple

import pandas as pd

from .abm_calibrate import load_params
from .abm_measure import OUT_DIR, exit_speed, load_run, measure
from .abm_model import BottleneckModel, start_positions

START_RUN = "4D010_w120_l200_h0"
WIDTHS = [0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
LENGTHS = [0.2, 2.0]
SEEDS = range(200, 205)
MAX_FRAMES = 10000


def one(task: Tuple[str, float, float, int]) -> Dict[str, object]:
    motivation, width, length, seed = task
    start = start_positions(load_run(START_RUN))
    sim = BottleneckModel(start, width, length, load_params(motivation), rng=seed).run(MAX_FRAMES)
    return {"motivation": motivation, "width_m": width, "length_m": length, "seed": seed,
            "tested_width": 0.6 <= width <= 1.6, **measure(sim), "exit_speed": exit_speed(sim)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [(m, w, length, s) for m in ("h0", "h1") for length in LENGTHS for w in WIDTHS for s in SEEDS]
    with ProcessPoolExecutor(6) as pool:
        table = pd.DataFrame(list(pool.map(one, tasks)))
    table["specific_flow"] = table["flow_per_s"] / table["width_m"]
    table.round(3).to_csv(OUT_DIR / "width_experiment.csv", index=False)
    keys = ["motivation", "length_m", "width_m"]
    cols = ["n_crossed", "flow_per_s", "specific_flow", "last_crossing_s", "front_density", "front_speed"]
    print(table.groupby(keys)[cols].mean().round(2).to_string())


if __name__ == "__main__":
    main()
