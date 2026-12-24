"""Check the calibrated model on runs that were not used for fitting, above all the 0.8 m runs.

Usage:
    python -m abm_mesa.abm_validate

Writes results/abm_mesa/reproduced/validation.csv (one row per run and measure) and results/abm_mesa/reproduced/validation_crossings.csv
(crossing times of the 0.8 m, 2 m long run). As a reference the flow is also compared with a straight line
fitted to flow and width of the calibration runs, which needs no simulation at all.
"""

from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .abm_calibrate import CALIBRATION, HELD_OUT, WEIGHTS, all_measures, load_params, simulate
from .abm_measure import OUT_DIR, crossing_times, load_run, run_info

SEEDS = range(100, 110)
MAIN_RUN = "4D030_w080_l200_h0"


def one_run(task: Tuple[str, str, int]) -> Tuple[Dict[str, float], np.ndarray]:
    name, motivation, seed = task
    sim = simulate(name, load_params(motivation), seed)
    return all_measures(sim), crossing_times(sim)


def line_baseline(real: Dict[str, Dict[str, float]], motivation: str, width: float) -> float:
    runs = CALIBRATION[motivation]
    slope, offset = np.polyfit([run_info(r)["width_m"] for r in runs], [real[r]["flow_per_s"] for r in runs], 1)
    return float(slope * width + offset)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plan = [(r, m, role) for m in CALIBRATION
            for role, runs in (("calibration", CALIBRATION[m]), ("held_out", HELD_OUT[m])) for r in runs]
    real = {r: all_measures(load_run(r)) for r, _, _ in plan}
    tasks = [(r, m, s) for r, m, _ in plan for s in SEEDS]
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(one_run, tasks))
    by_run = {r: [res for t, res in zip(tasks, results) if t[0] == r] for r, _, _ in plan}

    rows: List[Dict[str, object]] = []
    for name, motivation, role in plan:
        info = run_info(name)
        for key in ["n_crossed", *WEIGHTS]:
            sims = np.array([m.get(key, np.nan) for m, _ in by_run[name]], dtype=float)
            rows.append({**info, "role": role, "measure": key, "ground_truth": real[name][key],
                         "sim_mean": sims.mean(), "sim_sd": sims.std(ddof=1), "seeds": len(sims),
                         "error_pct": (sims.mean() / real[name][key] - 1) * 100,
                         "line_baseline": line_baseline(real, motivation, info["width_m"])
                         if key == "flow_per_s" else np.nan})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUT_DIR / "validation.csv", index=False)

    curves = [pd.DataFrame({"source": "ground_truth", "seed": -1, "time_s": crossing_times(load_run(MAIN_RUN))})]
    curves += [pd.DataFrame({"source": "simulation", "seed": s, "time_s": times})
               for s, (_, times) in zip(SEEDS, by_run[MAIN_RUN])]
    pd.concat(curves).round(3).to_csv(OUT_DIR / "validation_crossings.csv", index=False)

    wide = table.pivot(index=["role", "run"], columns="measure", values="error_pct")[list(WEIGHTS)]
    print("Error of the simulated mean in percent\n", wide.round(1).to_string())
    flow = table[table["measure"] == "flow_per_s"]
    print("\nFlow in people per second\n", flow[["role", "run", "ground_truth", "sim_mean", "sim_sd",
                                                 "line_baseline"]].round(2).to_string(index=False))
    print("\nMean absolute error in percent\n", wide.abs().groupby("role").mean().round(1).to_string())


if __name__ == "__main__":
    main()
