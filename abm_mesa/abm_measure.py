"""Measure flow, density and speed at the bottleneck. Used for ground truth and for simulated trajectories.

Usage:
    python -m abm_mesa.abm_measure

Writes results/abm_mesa/reproduced/ground_truth_measures.csv with one row per trajectory file. The neck starts at x = 0 m.
"""

import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRAJ_DIR = ROOT / "data" / "raw" / "juelich_2021" / "trajectories"
ARCHIVE_DIR = ROOT / "results" / "abm_mesa"
OUT_DIR = ARCHIVE_DIR / "reproduced"
FPS = 25.0

FRONT_X = (-1.2, -0.2)
FRONT_Y = 0.6
DOOR_X = (0.0, 0.2)
SPEED_HALF_WINDOW = 5


def run_info(name: str) -> Dict[str, object]:
    found = re.match(r"(4D\d+)_w(\d{3})_l(\d{3})_(h\w+)$", name)
    if not found:
        raise ValueError(f"cannot read width and length from {name}")
    length = int(found.group(3)) / 100.0
    return {"run": name, "width_m": int(found.group(2)) / 100.0,
            "length_m": 0.2 if length < 0.3 else length, "motivation": found.group(4)}


def load_run(name: str) -> pd.DataFrame:
    df = pd.read_csv(TRAJ_DIR / f"{name}.txt", sep=r"\s+", comment="#",
                     names=["id", "frame", "x", "y", "z", "marker"], usecols=["id", "frame", "x", "y"])
    return df.sort_values(["id", "frame"], ignore_index=True)


def crossing_times(df: pd.DataFrame, line_x: float = 0.0) -> np.ndarray:
    """First time in seconds at which each person passes line_x, sorted."""
    inside = df[df["x"] >= line_x].groupby("id")["frame"].min()
    started_before = df.groupby("id")["x"].first() < line_x
    return np.sort(inside[started_before.reindex(inside.index)].to_numpy()) / FPS


def add_speed(df: pd.DataFrame) -> pd.DataFrame:
    k = SPEED_HALF_WINDOW
    g = df.groupby("id")
    dt = (g["frame"].shift(-k) - g["frame"].shift(k)) / FPS
    out = df.copy()
    out["speed"] = np.hypot(g["x"].shift(-k) - g["x"].shift(k), g["y"].shift(-k) - g["y"].shift(k)) / dt
    return out


def measure(df: pd.DataFrame) -> Dict[str, float]:
    """Steady state values between the 10th and the 90th percent of all crossings at x = 0 m."""
    t = crossing_times(df)
    n = len(t)
    out = {"n_people": int(df["id"].nunique()), "n_crossed": n}
    if n < 10:
        return out
    lo, hi = int(0.1 * n), int(0.9 * n) - 1
    steady = add_speed(df)
    steady = steady[(steady["frame"] >= t[lo] * FPS) & (steady["frame"] <= t[hi] * FPS)]
    n_frames = int(round((t[hi] - t[lo]) * FPS)) + 1
    front = steady[steady["x"].between(*FRONT_X) & (steady["y"].abs() <= FRONT_Y)]
    door = steady[steady["x"].between(*DOOR_X)]
    area = (FRONT_X[1] - FRONT_X[0]) * 2 * FRONT_Y
    out.update({
        "flow_per_s": (hi - lo) / (t[hi] - t[lo]),
        "first_crossing_s": t[0],
        "last_crossing_s": t[-1],
        "median_gap_s": float(np.median(np.diff(t[lo:hi + 1]))),
        "front_density": len(front) / n_frames / area,
        "front_speed": float(front["speed"].mean()),
        "door_speed": float(door["speed"].mean()),
        "door_half_range_y": float((door["y"].quantile(0.99) - door["y"].quantile(0.01)) / 2),
    })
    return out


def exit_speed(df: pd.DataFrame) -> float:
    """Median speed between 1.2 and 1.8 m behind the entrance, where people walk away from the jam."""
    d = add_speed(df)
    return float(d.loc[d["x"].between(1.2, 1.8), "speed"].median())


def measure_all() -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for path in sorted(TRAJ_DIR.glob("*.txt")):
        df = load_run(path.stem)
        rows.append({**run_info(path.stem), **measure(df), "exit_speed": exit_speed(df)})
    return pd.DataFrame(rows)


def main() -> None:
    table = measure_all()
    table["specific_flow"] = table["flow_per_s"] / table["width_m"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "ground_truth_measures.csv"
    table.round(3).to_csv(out, index=False)
    print(table.round(2).drop(columns=["n_people", "first_crossing_s"]).to_string(index=False))
    print(f"\n{len(table)} runs written to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
