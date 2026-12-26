"""Check public report tables against archived evidence. Python 3.10+, standard library."""
import csv
import json
import re
from pathlib import Path
from statistics import mean, stdev
from collections import Counter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/processed"
CV = DATA / "cv/verified_dec20"
FIT = CV / "part_d_colab_20261219T135214654091Z"
CPU = CV / "laptop_results"
ABM = DATA / "netlogo/verified_dec20"
RUN = ABM / "experiment_overnight_20261219T201928916833Z"


def rows(path, **conditions):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return [r for r in csv.DictReader(source)
                if all(r[k] == str(v) for k, v in conditions.items())]


def one(path, **conditions):
    (row,) = rows(path, **conditions)
    return row


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return path.read_text(encoding="utf-8")


def verify():
    main, report = (read(ROOT / p) for p in ("README.md", "docs/RESULTS.md"))
    for text in (main, report):
        for url in re.findall(r'\]\(([^)#]+)\)', text):
            if "://" not in url:
                folder = ROOT if text == main else ROOT / "docs"
                check((folder / url).exists(), url)

    # The first correction fitted three recordings. The model used a separate fit.
    for path, y0 in [(ROOT / "data/clips/legacy/mapping_v2.json", 1090),
                     (CV / "mapping_train_only.json", 1092)]:
        coeff = json.loads(read(path))["coefficients"]
        def x_at(y):
            terms = [.035**i * ((y-1500)/1000)**j for i in range(4) for j in range(4-i)]
            return sum(t * c[0] for t, c in zip(terms, coeff, strict=True))
        check(x_at(y0) > 0 > x_at(y0+1), path)
    check(json.loads(read(CV / "mapping_train_only.json"))["recording"].startswith("4D010"), "fit")
    old = rows(ROOT / "legacy/results/audit/small_416_vs_640_comparison.csv")
    for metric, values in [("MOTA (%)", ["-6.63", "4.78"]), ("IDF1 (%)", ["5.26", "28.94"])]:
        check(next(list(r.values())[1:] for r in old if r["Metric"] == metric) == values, metric)
    nano = one(ROOT / "legacy/results/audit/nano_diagnosis.csv", Configuration="nano-416")
    check((nano["Total Detections"], nano["Unique Tracks"]) == ("61", "0")
          and float(nano["Conf Max"]) < .25, "diagnostic")
    grid = rows(DATA / "cv/legacy/model_comparison_grid.csv")
    for key in ("Total Detections", "Unique Tracks"):
        best = max(grid, key=lambda r: int(r[key]))
        check((best["Model"], best["Input Size"]) == ("YOLOv8-small", "640"), key)
    c01 = one(CV / "baseline_0p5.csv", clip_id="C01", method="full640")
    check(float(c01["match_distance_m"]) == .5 and float(c01["recall"]) == 0
          and c01["frames_without_predictions"] == "250", "C01")
    cfg = json.loads(read(FIT / "deployment/deployment_config.json"))
    check((cfg["seed"], cfg["imgsz"], cfg["position_gate_m"]) == (123, 640, .5) and len(cfg["tiles"]) == 4, "export")
    selection = json.loads(read(FIT / "frozen_selection.json"))
    check(selection["box"] == "024" and selection["ranking"][0]["name"] == "colour_B"
          and not selection["test_used_for_selection"], "validation")
    names = {"COCO YOLOv8s": "coco_v8s", "Wesjos nano": "wesjos_n",
             "Wesjos small": "wesjos_s", "TinyLens": "tinylens", "Green-hat tracking": "green_hat",
             "Fine-tuned, seed 123": "colour_B_seed123", "Fine-tuned, seed 42": "colour_B_seed42"}
    for label, name in names.items():
        values = []
        for split in ("validation", "test"):
            row = one(FIT / "detection_metrics.csv", split=split, name=name, colour="original")
            f1 = 200*int(row["hits"])/(int(row["gt_obs"])+int(row["pred_obs"]))
            check(abs(f1-float(row["f1_pct"])) <= .00501, (label, split, f1))
            values.append(str(float(row["f1_pct"])))
        line = "| " + " | ".join([label] + values) + " |"
        check(line in main and line in report, line)

    for backend, label in [("onnxruntime", "ONNX Runtime"), ("openvino", "OpenVINO")]:
        for stride in (1, 2, 3):
            key = dict(backend=backend, stride=stride)
            times = rows(CPU / "laptop_repeat_timings.csv", **key)
            acc = rows(CPU / "laptop_repeat_accuracy.csv", **key)
            expected = 2 if stride == 1 else 3
            for group in (times, acc):
                check(sorted(int(r["repeat"]) for r in group) == list(range(1, expected+1)), key)
            speeds = [int(r["source_frames"])/float(r["wall_s"]) for r in times]
            check(all(r["source_frames"] == "1530" for r in times), key)
            f, sd = mean(speeds), stdev(speeds)
            identity, mota = [100*mean(float(r[m]) for r in acc) for m in ("idf1", "mota")]
            line = (f"| {label} | {stride} | {expected} | {f:.2f} ± {sd:.2f} | "
                    f"{f/25:.3f} | {identity:.2f} | {mota:.2f} |")
            check(line in main and line in report, line)
            summary = one(CPU / "laptop_summary.csv", **key)
            accuracy = one(CPU / "laptop_accuracy_summary.csv", **key)
            for source, field, value in [(summary, "end_to_end_fps_mean", f),
                                         (summary, "end_to_end_fps_sd", sd),
                                         (accuracy, "idf1_mean", identity/100),
                                         (accuracy, "mota_mean", mota/100)]:
                check(abs(float(source[field])-value) < 1e-6, field)
        live = one(CPU / "live_decode_timing.csv", backend=backend)
        phrase = f"{300/float(live['wall_s']):.2f} FPS on {label}"
        check(live["source_frames"] == live["detector_calls"] == "300"
              and float(live["source_fps"]) == 25 and phrase in main and phrase in report, phrase)

    mesa = one(ROOT / "results/abm_mesa/held_out_flow_summary.csv")
    check(mesa["recordings"] == "6", "Mesa count")
    for k in ("mesa", "width_baseline"):
        value = f"{float(mesa[k+'_mean_absolute_percent_error']):.1f}%"
        check(value in main and value in report, k)
    for method, exits in [("petrack", "60"), ("hats", "63")]:
        row = one(ROOT / "legacy/results/netlogo_w_windows.csv", clip_id="W01", method=method)
        check((row["observed_exits"], row["simulated_exits"]) == ("17", exits), method)
    split = rows(ABM / "recording_inventory_split.csv")
    check(Counter(r["abm_split"] for r in split) ==
          dict(train=8, validation=4, test=5, excluded=7), "split")
    for r in rows(ROOT / "data/splits/recordings.csv"):
        count = sum(a["abm_split"] == r["split"] for a in split)
        check(f'| {r["split"]} | {r["recording"]} | {count} |' in main, r["recording"])
    receipt = json.loads(read(RUN / "completed.json"))
    for field, count in [("training", 200), ("validation", 40), ("test", 25), ("source_comparison", 125)]:
        check(receipt[field+"_runs"] == count, field)
        if field != "validation":
            check(len(rows(RUN / (field+"_per_seed.csv"))) == count, field)
    results = rows(RUN / "test_summary.csv")
    check(all(float(x["simulated_gate_flow_mean"]) < float(x["observed_gate_flow"]) for x in results), "direction")
    check(len(results) == 5, "test split")
    for field, col in [("abm_mae", "simulated_gate_flow"), ("baseline_mae", "baseline_flow")]:
        errors = []
        for r in results:
            group = rows(RUN / "test_per_seed.csv", recording=r["recording"])
            check(len({g["seed"] for g in group}) == 5, "test seeds")
            errors.append(abs(mean(float(g[col]) for g in group)-float(r["observed_gate_flow"])))
        value = mean(errors)
        check(abs(value-float(one(RUN / "baseline_comparison.csv")[field])) < 1e-8, field)
        check(f"{value:.3f}" in main and f"{value:.3f}" in report, field)
    for r in rows(RUN / "source_comparison_summary.csv"):
        if r["input_id"].startswith("C01_"):
            values = [r[k] for k in ("method", "initial_agents", "scheduled_arrivals",
                                      "observed_gate_count", "simulated_gate_count_mean")]
            check("| " + " | ".join(values) + " |" in report, values)
    print("PASS: projection, historic grid, F1, cached and live timing, tracking, splits, Mesa and NetLogo")


if __name__ == "__main__":
    verify()
