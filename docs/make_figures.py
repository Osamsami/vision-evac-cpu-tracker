"""Draw release figures from the recorded CSVs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CV = ROOT / "data/processed/cv/verified_dec20"
TRAINED = CV / "part_d_colab_20261219T135214654091Z"
CPU = CV / "laptop_results"
ABM = ROOT / "data/processed/netlogo/verified_dec20/experiment_overnight_20261219T201928916833Z"
OUT = ROOT / "docs/assets"
BLUE, GREEN, GOLD = "#25649e", "#057a63", "#d79a25"
DETECTORS = {
    "coco_v8s": "COCO YOLOv8s", "wesjos_n": "Wesjos nano", "wesjos_s": "Wesjos small",
    "tinylens": "TinyLens", "green_hat": "Green hats", "colour_B_seed123": "Fine-tuned, seed 123",
}

def plot(name, title, ylabel, labels, series, *, errors=None, goal=None):
    fig, ax = plt.subplots(figsize=(9.2, 4.3), layout="constrained")
    x = np.arange(len(labels))
    width = 0.76 / len(series)
    for i, ((legend, values), color) in enumerate(zip(series.items(), (BLUE, GREEN, GOLD))):
        ax.bar(x + (i - (len(series) - 1) / 2) * width, values, width, label=legend,
               color=color, yerr=errors.get(legend) if errors else None, capsize=3)
    if goal is not None:
        ax.axhline(goal, color=GOLD, linestyle="--", label="Source video: 25 FPS")
    ax.set(title=title, ylabel=ylabel, xticks=x, xticklabels=labels)
    ax.tick_params(axis="x", labelrotation=12 if len(labels) > 4 else 0)
    ax.grid(axis="y", alpha=.23)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.savefig(OUT / name, dpi=160, metadata={"Software": None, "Author": "Osam Sami and Muhammad Haris Khan"})
    plt.close(fig)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(TRAINED / "detection_metrics.csv")
    d = d[d.colour.eq("original")].pivot(index="name", columns="split", values="f1_pct").loc[list(DETECTORS)]
    plot("detection-f1.png", "Detection at a 0.50 m matching distance", "Position F1 (%)",
         list(DETECTORS.values()), {"Validation": d.validation, "Test": d.test})
    a = pd.read_csv(CPU / "laptop_accuracy_summary.csv")
    ort = a[a.backend.eq("onnxruntime")].sort_values("stride")
    plot("tracking.png", "Fine-tuned tracker on the test recording", "Score (%)",
         [f"Stride {s}" for s in ort.stride], {"IDF1": 100 * ort.idf1_mean, "MOTA": 100 * ort.mota_mean})
    s = pd.read_csv(CPU / "laptop_summary.csv")
    speeds = {name: s[s.backend.eq(key)].sort_values("stride") for name, key in (("ONNX Runtime", "onnxruntime"), ("OpenVINO", "openvino"))}
    plot("cpu-speed.png", "Laptop CPU throughput with cached frames", "Source frames per second",
         [f"Stride {s}" for s in ort.stride], {k: v.end_to_end_fps_mean for k, v in speeds.items()},
         errors={k: v.end_to_end_fps_sd for k, v in speeds.items()}, goal=25)
    x = pd.read_csv(TRAINED / "colour_ablation_summary.csv", skiprows=3, header=None)
    x = x.pivot(index=1, columns=0, values=2).loc[["original", "hue_shift", "grayscale"]]
    plot("colour-augmentation.png", "Colour stress test, mean across two training seeds", "Position F1 (%)",
         ["Original", "Hue shifted", "Grayscale"], {"Without colour augmentation": x.A, "With colour augmentation": x.B})
    t = pd.read_csv(ABM / "test_summary.csv")
    plot("netlogo-held-out.png", "Absolute entrance-flow error on held-out recordings", "People per second",
         t.recording.str[:5].tolist(), {"NetLogo, error of mean prediction": t.abs_error_of_mean_flow, "Width-only baseline": t.baseline_flow_abs_error})
    x = pd.read_csv(ABM / "source_comparison_summary.csv")
    x = x[x.input_id.str.startswith("C01_")].set_index("method")
    order = ["video_wholeframe", "tiles3", "green_hat", "fine_tuned_seed123", "petrack"]
    x = x.loc[order]
    plot("input-source.png", "C01 entrance crossings by source, five simulation seeds", "Crossings over 10 seconds",
         ["Whole-frame", "Tiled", "Green hats", "Fine-tuned", "PeTrack"],
         {"Observed": x.observed_gate_count, "Simulated mean": x.simulated_gate_count_mean},
         errors={"Simulated mean": x.simulated_gate_count_std})

if __name__ == "__main__":
    main()
