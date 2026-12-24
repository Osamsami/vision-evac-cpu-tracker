"""
Gradio Research Dashboard.
Shows tracking output, evaluation metrics and the agent-based model. Every number is read from the result files.

Usage:
    python legacy/dashboard.py
    python legacy/dashboard.py --port 7861 --no-browser
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "legacy" / "results"
CV_LOGS = ROOT / "data" / "processed" / "cv" / "legacy"
PLOTS = RESULTS / "plots"
ABM = ROOT / "results" / "abm_mesa"
MISSING = "not available"

CSS = """
.gradio-container {max-width: 1280px !important; margin: auto !important}
.tile {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 12px 16px;
       background: var(--block-background-fill); height: 100%}
.tile .name {font-size: 13px; color: var(--body-text-color-subdued)}
.tile .value {font-size: 24px; font-weight: 600; color: var(--body-text-color); line-height: 1.4}
.tile .hint {font-size: 12px; color: var(--body-text-color-subdued)}
"""

MAPPING_NOTE = ("**Known problem:** the tracking results here use the old pixel to metre mapping of `legacy/src/tracker.py`, which "
                "puts the neck entrance at the wrong place in the image. Positions, recall, density and flow are affected.")

MEASURES = {"flow_per_s": "Flow (people/s)", "last_crossing_s": "Evacuation time (s)",
            "front_density": "Density in front (people/m²)", "front_speed": "Speed in front (m/s)",
            "door_speed": "Speed at the door (m/s)", "exit_speed": "Speed at the exit (m/s)"}


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def fmt(value: object, unit: str = "", digits: int = 2) -> str:
    return MISSING if value is None or pd.isna(value) else f"{float(value):.{digits}f}{unit}"


def tile(name: str, value: str, hint: str = "") -> str:
    return f"<div class='tile'><div class='name'>{name}</div><div class='value'>{value}</div><div class='hint'>{hint}</div></div>"


def tiles(items: List[Tuple[str, str, str]]) -> None:
    with gr.Row(equal_height=True):
        for item in items:
            with gr.Column(min_width=150):
                gr.HTML(tile(*item))


def image(path: Path, label: str) -> None:
    if path.exists():
        gr.Markdown(f"**{label}**")
        gr.Image(value=str(path), show_label=False, interactive=False)
    else:
        gr.Markdown(f"`{path.relative_to(ROOT).as_posix()}` was not found.")


def table(df: pd.DataFrame, empty: str) -> None:
    if df.empty:
        gr.Markdown(empty)
    else:
        gr.Dataframe(value=df, interactive=False, wrap=True)


def v2_runs() -> pd.DataFrame:
    runs = read_table(CV_LOGS / "runs.csv")
    if "v2_corridor_recall_pct" not in runs:
        return pd.DataFrame()
    return runs[runs["v2_corridor_recall_pct"].notna()]


def setup_name(run: pd.Series) -> str:
    detector = "no network" if pd.isna(run["model"]) or run["model"] == "none" else str(run["model"])
    size = "" if pd.isna(run["imgsz"]) else f" at {int(run['imgsz'])} px"
    return f"{run['clip_id']}, {detector}{size}, {run['preprocessing']}"


def v2_tiles(run_id: Optional[str]) -> str:
    """HTML with the v2 metrics of one run."""
    runs = v2_runs()
    rows = runs[runs["run_id"] == run_id] if len(runs) else runs
    if rows.empty:
        return "No run with v2 metrics was found in data/processed/cv/legacy/runs.csv."
    r = rows.iloc[0]
    items = []
    for zone, label in (("approach", "Approach zone"), ("corridor", "Corridor zone")):
        items += [(f"{label}, recall", fmt(r[f"v2_{zone}_recall_pct"], "%"), f"{int(r[f'v2_{zone}_gt_obs'])} true positions"),
                  (f"{label}, precision", fmt(r[f"v2_{zone}_precision_pct"], "%"), "match radius 1 m"),
                  (f"{label}, F1", fmt(r[f"v2_{zone}_f1_pct"], "%"), "recall and precision combined"),
                  (f"{label}, IDF1", fmt(r[f"v2_{zone}_idf1_pct"], "%"), "identity kept over time")]
    items.append(("Density error", fmt(r["v2_density_mae"], " people/m²"), f"neck width {fmt(r['v2_width_m'], ' m', 1)}"))
    items.append(("Frames without prediction", str(int(r["v2_frames_without_pred"])), f"of {int(r['frames_in_clip'])} frames"))
    grid = "display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px"
    head = f"<p>{setup_name(r)}. {r['notes']}</p>"
    return head + f"<div style='{grid}'>" + "".join(tile(*i) for i in items) + "</div>"


def width_summary(motivation: str, length: float, width: float) -> pd.DataFrame:
    """Simulated values for one geometry next to the experiment with the same geometry, if there is one."""
    sim = read_table(ABM / "width_experiment.csv")
    real = read_table(ABM / "ground_truth_measures.csv")
    if sim.empty:
        return sim
    s = sim[(sim["motivation"] == motivation) & (sim["length_m"] == length) & (sim["width_m"] == width)]
    r = real[(real["motivation"] == motivation) & (real["length_m"] == length) & (real["width_m"] == width)]
    return pd.DataFrame([{
        "Measure": label, "Simulation mean": fmt(s[key].mean()),
        "Simulation range": f"{s[key].min():.2f} to {s[key].max():.2f}",
        "Experiment": fmt(r[key].iloc[0]) if len(r) else "no experiment",
    } for key, label in MEASURES.items()])


def validation_table() -> pd.DataFrame:
    d = read_table(ABM / "validation.csv")
    if d.empty:
        return d
    d = d[d["measure"].isin(MEASURES)].copy()
    d["measure"] = d["measure"].map(MEASURES)
    d["role"] = d["role"].str.replace("_", " ")
    cols: Dict[str, str] = {"run": "Run", "role": "Role", "measure": "Measure", "ground_truth": "Experiment",
                            "sim_mean": "Simulation", "sim_sd": "Std. dev.", "error_pct": "Error (%)"}
    return d.sort_values(["role", "run"], ascending=[False, True])[list(cols)].rename(columns=cols).round(2)


def overview_tab() -> None:
    gr.Markdown(MAPPING_NOTE)
    logs = read_table(CV_LOGS / "experiment_logs.csv")
    if logs.empty:
        gr.Markdown("`data/processed/cv/legacy/experiment_logs.csv` was not found.")
    else:
        r = logs.iloc[-1]
        gr.Markdown(f"### Reference run {r['Experiment_ID']}\n{r['Model']} at {r['Input_Resolution']} px on "
                    f"{r['Device']}, scored with the original metrics")
        tiles([("CPU speed", fmt(r["CPU_FPS"], " FPS"), f"{fmt(r['Inference_Time_ms'], ' ms', 1)} per frame"),
               ("MOTA", fmt(r["MOTA_pct"], "%"), "tracking accuracy"), ("IDF1", fmt(r["IDF1_pct"], "%"), "identity kept"),
               ("MOTP", fmt(r["MOTP_m"], " m", 3), "position error")])
        tiles([("Flow, predicted", fmt(r["Mean_Flow_Pred_peds_s"], " people/s"), f"true value {fmt(r['Mean_Flow_GT_peds_s'])}"),
               ("Density, predicted", fmt(r["Mean_Density_Pred_peds_m2"], " people/m²"),
                f"true value {fmt(r['Mean_Density_GT_peds_m2'])}"),
               ("Misses", str(int(r["Misses"])), f"{int(r['False_Positives'])} false positives"),
               ("ID switches", str(int(r["ID_Switches"])), "")])
    with gr.Row():
        with gr.Column():
            video = CV_LOGS / "annotated_output.mp4"
            if video.exists():
                gr.Markdown("**Tracking output**")
                gr.Video(value=str(video), show_label=False, interactive=False, autoplay=False)
            else:
                gr.Markdown("`data/processed/cv/legacy/annotated_output.mp4` was not found.")
        with gr.Column():
            image(PLOTS / "trajectory_comparison.png", "True and predicted paths")


def tracking_tab() -> None:
    gr.Markdown("### Metrics v2\nThese count every frame of the clip, only use the area covered by ground truth and "
                "use the real neck width.")
    runs = [(f"{r['run_id']}: {setup_name(r)}", r["run_id"]) for _, r in v2_runs().iterrows()]
    first = runs[0][1] if runs else None
    choice = gr.Dropdown(runs, value=first, label="Run")
    choice.change(v2_tiles, choice, gr.HTML(v2_tiles(first)))
    with gr.Row():
        with gr.Column():
            image(PLOTS / "density_heatmap.png", "Density, true and predicted")
        with gr.Column():
            image(PLOTS / "flow_rate_comparison.png", "Flow over time")
    with gr.Accordion("Model comparison on CPU", open=False):
        table(read_table(CV_LOGS / "model_comparison_grid.csv"), "No comparison grid found.")
    with gr.Accordion("Experiment log", open=False):
        table(read_table(CV_LOGS / "experiment_logs.csv"), "No experiment log found.")
    with gr.Accordion("All logged runs", open=False):
        table(read_table(CV_LOGS / "runs.csv"), "No runs found.")


def abm_tab() -> None:
    val = read_table(ABM / "validation.csv")
    if val.empty:
        gr.Markdown("No model results yet. See `results/abm_mesa/README.md` for reproduction commands.")
        return
    main = val[val["run"] == "4D030_w080_l200_h0"].set_index("measure")
    gr.Markdown("### Agent-based model in Mesa\nCalibrated on experiments with other widths, then tested on the "
                "0.8 m run, which was not used for the fit.")
    tiles([(f"{MEASURES[k]}, 0.8 m run", fmt(main.loc[k, "sim_mean"]),
            f"experiment {fmt(main.loc[k, 'ground_truth'])}, error {main.loc[k, 'error_pct']:+.1f}%")
           for k in ("flow_per_s", "last_crossing_s", "front_density", "front_speed")])
    with gr.Row():
        with gr.Column():
            image(ABM / "plots" / "validation_w080.png", "Validation on the 0.8 m run")
        with gr.Column():
            image(ABM / "plots" / "validation_errors.png", "Error per measure and run")
    sim = read_table(ABM / "width_experiment.csv")
    if not sim.empty:
        gr.Markdown("### Width experiment\nThe same starting crowd at different neck widths and lengths.")
        with gr.Row():
            mot = gr.Radio([("normal (h0)", "h0"), ("hurried (h1)", "h1")], value="h0", label="Motivation")
            length = gr.Radio(sorted(sim["length_m"].unique().tolist()), value=0.2, label="Neck length (m)")
            width = gr.Dropdown(sorted(sim["width_m"].unique().tolist()), value=0.8, label="Neck width (m)")
        out = gr.Dataframe(value=width_summary("h0", 0.2, 0.8), interactive=False)
        for control in (mot, length, width):
            control.change(width_summary, [mot, length, width], out)
        with gr.Row():
            with gr.Column():
                image(ABM / "plots" / "width_flow.png", "Flow and neck width")
            with gr.Column():
                image(ABM / "plots" / "width_time.png", "Evacuation time and neck width")
    with gr.Accordion("Validation table", open=False):
        table(validation_table(), "No validation results found.")
    with gr.Accordion("Calibrated parameters", open=False):
        table(read_table(ABM / "calibrated_params.csv"), "No parameters found.")


def files_tab() -> None:
    paths = [RESULTS / "predictions_best.csv", CV_LOGS / "runs.csv", ABM / "validation.csv",
             ABM / "width_experiment.csv", ABM / "ground_truth_measures.csv", ABM / "calibrated_params.csv"]
    gr.File(value=[str(p) for p in paths if p.exists()], label="Result files", file_count="multiple", interactive=False)


def build_dashboard() -> gr.Blocks:
    with gr.Blocks(title="Pedestrian Evacuation Tracking Dashboard") as demo:
        gr.Markdown("# Pedestrian Evacuation Tracking Dashboard\nPedestrian tracking on CPU and an agent-based model "
                    "of a bottleneck, Jülich 2021 data.")
        for name, build in (("Overview", overview_tab), ("Tracking", tracking_tab), ("Agent-based model", abm_tab),
                            ("Files", files_tab)):
            with gr.Tab(name):
                build()
    return demo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = p.parse_args()
    print(f"Starting the dashboard on http://127.0.0.1:{args.port}")
    build_dashboard().launch(server_name="127.0.0.1", server_port=args.port, share=False,
                             inbrowser=not args.no_browser, theme=gr.themes.Soft(primary_hue="blue"), css=CSS)


if __name__ == "__main__":
    main()
