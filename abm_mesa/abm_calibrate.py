"""Fit the bottleneck model to ground truth trajectories.

Usage:
    python -m abm_mesa.abm_calibrate --motivation h0
    python -m abm_mesa.abm_calibrate --motivation h1

The split is fixed here: no 0.8 m run and no run listed in HELD_OUT is ever used for fitting.
Every tested parameter set is written to results/abm_mesa/reproduced/calibration_<motivation>.csv and the best one to
results/abm_mesa/reproduced/calibrated_params.csv.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .abm_measure import ARCHIVE_DIR, OUT_DIR, exit_speed, load_run, measure, run_info
from .abm_model import BottleneckModel, Params, start_positions

CALIBRATION = {
    "h0": ["4D010_w120_l200_h0", "4D050_w160_l021_h0", "4D070_w120_l021_h0", "4D090_w100_l021_h0",
           "4D300_w060_l021_h0"],
    "h1": ["4D020_w120_l200_h1", "4D060_w160_l021_h1", "4D080_w120_l021_h1", "4D100_w100_l021_h1"],
}
HELD_OUT = {
    "h0": ["4D030_w080_l200_h0", "4D110_w080_l021_h0", "4D200_w070_l021_h0"],
    "h1": ["4D040_w080_l200_h1", "4D120_w080_l021_h1", "4D210_w070_l021_h1"],
}
BOUNDS = {"time_gap": (0.4, 1.4), "body": (0.26, 0.40), "repulsion": (0.5, 6.0), "relax_time": (0.2, 1.2),
          "free_speed": (0.9, 1.5)}
WEIGHTS = {"flow_per_s": 3.0, "last_crossing_s": 1.0, "front_density": 1.0, "front_speed": 1.0,
           "door_speed": 1.0, "exit_speed": 1.0}


def simulate(name: str, params: Params, seed: int) -> pd.DataFrame:
    """Simulate one experiment with its real width, length and starting positions."""
    real = load_run(name)
    info = run_info(name)
    model = BottleneckModel(start_positions(real), info["width_m"], info["length_m"], params, rng=seed)
    return model.run(2 * int(real["frame"].max()))


def all_measures(df: pd.DataFrame) -> Dict[str, float]:
    return {**measure(df), "exit_speed": exit_speed(df)}


def relative_errors(sim: Dict[str, float], real: Dict[str, float]) -> Dict[str, float]:
    """Relative error per measure. A jam that never clears counts as an error of 100 percent."""
    if sim["n_crossed"] < 0.95 * real["n_crossed"]:
        return {k: -1.0 for k in WEIGHTS}
    return {k: sim[k] / real[k] - 1.0 for k in WEIGHTS}


def score(task: Tuple[str, Dict[str, float], int]) -> float:
    """Weighted mean of the squared relative errors for one run, parameter set and seed."""
    name, values, seed = task
    err = relative_errors(all_measures(simulate(name, Params(**values), seed)), all_measures(load_run(name)))
    return sum(WEIGHTS[k] * err[k] ** 2 for k in WEIGHTS) / sum(WEIGHTS.values())


def evaluate_sets(pool: ProcessPoolExecutor, sets: List[Dict[str, float]], runs: List[str], seeds: List[int],
                  stage: str) -> pd.DataFrame:
    tasks = [(r, s, seed) for s in sets for r in runs for seed in seeds]
    scores = np.array(list(pool.map(score, tasks))).reshape(len(sets), -1)
    table = pd.DataFrame(sets)
    table["loss"] = np.sqrt(scores.mean(axis=1))
    table["stage"], table["seeds"] = stage, len(seeds)
    return table.sort_values("loss", ignore_index=True)


def sample(centre: Dict[str, float], spread: float, n: int, seed: int) -> List[Dict[str, float]]:
    """Latin hypercube samples in a box around centre. spread = 1 covers the full bounds."""
    lo = np.array([max(b[0], centre[k] - spread * (b[1] - b[0]) / 2) for k, b in BOUNDS.items()])
    hi = np.array([min(b[1], centre[k] + spread * (b[1] - b[0]) / 2) for k, b in BOUNDS.items()])
    points = qmc.scale(qmc.LatinHypercube(len(BOUNDS), seed=seed).random(n), lo, hi)
    return [dict(zip(BOUNDS, map(float, row))) for row in points.round(4)]


def calibrate(motivation: str, workers: int, n_first: int, n_next: int) -> None:
    runs = CALIBRATION[motivation]
    assert not set(runs) & set(sum(HELD_OUT.values(), [])) and not any("_w080_" in r for r in runs)
    middle = {k: sum(b) / 2 for k, b in BOUNDS.items()}
    began = time.time()
    with ProcessPoolExecutor(workers) as pool:
        tables = [evaluate_sets(pool, sample(middle, 1.0, n_first, 0), runs, [0], "wide")]
        for i, spread in enumerate((0.4, 0.15)):
            best = tables[-1].loc[0, list(BOUNDS)].to_dict()
            tables.append(evaluate_sets(pool, [best] + sample(best, spread, n_next, i + 1), runs, [0, 1],
                                        f"narrow{i + 1}"))
            print(f"{tables[-1].loc[0, 'stage']}: best loss {tables[-1].loc[0, 'loss']:.4f}"
                  f"  after {time.time() - began:.0f} s", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).round(4).to_csv(OUT_DIR / f"calibration_{motivation}.csv", index=False)

    best = tables[-1].iloc[0]
    row = {"motivation": motivation, **asdict(Params(**best[list(BOUNDS)].to_dict())),
           "loss": round(float(best["loss"]), 4), "calibration_runs": " ".join(runs)}
    path = OUT_DIR / "calibrated_params.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(old):
        old = old[old["motivation"] != motivation]
    pd.concat([old, pd.DataFrame([row])]).sort_values("motivation").to_csv(path, index=False)
    print(pd.Series(row).to_string())


def load_params(motivation: str) -> Params:
    saved = ARCHIVE_DIR / "calibrated_params.csv"
    reproduced = OUT_DIR / saved.name
    table = pd.read_csv(saved)
    if reproduced.is_file():
        table = pd.concat([table, pd.read_csv(reproduced)]).drop_duplicates("motivation", keep="last")
    table = table.set_index("motivation")
    return Params(**{k: float(table.loc[motivation, k]) for k in asdict(Params())})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--motivation", choices=list(CALIBRATION), default="h0")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--first", type=int, default=120, help="parameter sets in the first wide search")
    p.add_argument("--next", type=int, default=40, help="parameter sets in each of the two narrow searches")
    args = p.parse_args()
    calibrate(args.motivation, args.workers, args.first, args.next)


if __name__ == "__main__":
    main()
