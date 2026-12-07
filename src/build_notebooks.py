"""
Build and execute Jupyter notebooks.
Generates clean notebooks with standard technical headings and inline visual outputs.
Does not re-run tracking inference; loads existing results.
"""

import os
import nbformat as nbf
from nbclient import NotebookClient


def create_and_execute_nb01():
    nb = nbf.v4.new_notebook()

    nb.cells.append(nbf.v4.new_markdown_cell(
        "# 01. Tracking Experiments: Model & Resolution Comparison\n"
        "**Dataset:** Jülich 2021 Pedestrian Dynamics Archive (`4D010_w120_l200_h0.mp4`)  \n"
        "**Device:** Strictly CPU (`device='cpu'`)\n\n"
        "---\n"
        "### Overview\n"
        "This notebook evaluates ByteTrack paired with YOLOv8 on CPU across a 4-way grid:\n"
        "- YOLOv8-nano vs YOLOv8-small\n"
        "- Input resolution: 416 vs 640\n"
        "Metrics tracked: CPU FPS, inference latency, detections, and track continuity."
    ))

    nb.cells.append(nbf.v4.new_code_cell(
        "%matplotlib inline\n"
        "import os\n"
        "import sys\n"
        "import cv2\n"
        "import torch\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n\n"
        "sys.path.append(os.path.abspath('..'))\n"
        "from src.tracker import DEVICE\n\n"
        "print(f'PyTorch: {torch.__version__} | Device: {DEVICE}')\n"
        "assert DEVICE == 'cpu', 'Pipeline must execute on CPU.'"
    ))

    nb.cells.append(nbf.v4.new_markdown_cell(
        "### Video Input Properties"
    ))

    nb.cells.append(nbf.v4.new_code_cell(
        "video_path = '../Data/juelich_2021/videos/4D010_w120_l200_h0.mp4'\n"
        "cap = cv2.VideoCapture(video_path)\n"
        "w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))\n"
        "h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))\n"
        "fps = cap.get(cv2.CAP_PROP_FPS)\n"
        "total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))\n"
        "cap.release()\n\n"
        "print(f'Resolution: {w}x{h} | FPS: {fps:.1f} | Total Frames: {total} ({total/fps:.1f} s)')"
    ))

    nb.cells.append(nbf.v4.new_markdown_cell(
        "### Benchmark Grid Results\n"
        "Comparison of throughput (CPU FPS) and detection recall across models and resolutions."
    ))

    nb.cells.append(nbf.v4.new_code_cell(
        "grid_path = '../results/model_comparison_grid.csv'\n"
        "df_grid = pd.read_csv(grid_path)\n"
        "df_grid"
    ))

    nb.cells.append(nbf.v4.new_markdown_cell(
        "### Throughput vs Detection Recall Analysis"
    ))

    nb.cells.append(nbf.v4.new_code_cell(
        "fig, ax1 = plt.subplots(figsize=(9, 5), dpi=300, constrained_layout=True)\n\n"
        "labels = [f\"{r['Model']}\\n@{r['Resolution']}\" for _, r in df_grid.iterrows()]\n"
        "x = np.arange(len(labels))\n"
        "width = 0.35\n\n"
        "color1 = '#1f77b4'\n"
        "color2 = '#ff7f0e'\n\n"
        "rects1 = ax1.bar(x - width/2, df_grid['CPU FPS'], width, label='CPU FPS', color=color1, edgecolor='k', linewidth=0.8)\n"
        "ax1.set_ylabel('CPU Throughput (FPS)', color=color1, fontsize=12, fontweight='bold')\n"
        "ax1.tick_params(axis='y', labelcolor=color1)\n"
        "ax1.set_xticks(x)\n"
        "ax1.set_xticklabels(labels, fontsize=11)\n"
        "ax1.set_ylim(0, 13)\n"
        "ax1.grid(True, linestyle='--', alpha=0.3)\n\n"
        "for rect in rects1:\n"
        "    h = rect.get_height()\n"
        "    ax1.annotate(f'{h:.2f}', xy=(rect.get_x() + rect.get_width() / 2, h),\n"
        "                 xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=9, fontweight='bold', color=color1)\n\n"
        "ax2 = ax1.twinx()\n"
        "rects2 = ax2.bar(x + width/2, df_grid['Total Detections'], width, label='Total Detections', color=color2, edgecolor='k', linewidth=0.8)\n"
        "ax2.set_ylabel('Total Detections (Evaluation Window)', color=color2, fontsize=12, fontweight='bold')\n"
        "ax2.tick_params(axis='y', labelcolor=color2)\n"
        "ax2.set_ylim(0, 200)\n\n"
        "for rect in rects2:\n"
        "    h = rect.get_height()\n"
        "    ax2.annotate(f'{int(h)}', xy=(rect.get_x() + rect.get_width() / 2, h),\n"
        "                 xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=9, fontweight='bold', color=color2)\n\n"
        "plt.title('CPU Throughput vs Detection Recall Across Model Configurations', fontsize=13, fontweight='bold', pad=12)\n"
        "lines1, labels1 = ax1.get_legend_handles_labels()\n"
        "lines2, labels2 = ax2.get_legend_handles_labels()\n"
        "ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', framealpha=0.9)\n\n"
        "out_plot = '../results/plots/cpu_throughput_vs_detection_recall.png'\n"
        "os.makedirs(os.path.dirname(out_plot), exist_ok=True)\n"
        "fig.savefig(out_plot, dpi=300, bbox_inches='tight')\n"
        "plt.show()"
    ))

    nb.cells.append(nbf.v4.new_markdown_cell(
        "### Best Model Selection & Predicted Trajectories\n"
        "YOLOv8-small @ 640x640 provides the highest detection count and persistent tracks while maintaining 5.77 FPS on CPU."
    ))

    nb.cells.append(nbf.v4.new_code_cell(
        "preds_path = '../results/predictions_best.csv'\n"
        "df_preds = pd.read_csv(preds_path)\n"
        "print(f'Total Predictions: {len(df_preds)}')\n"
        "print(f'Unique Tracks: {df_preds[\"track_id\"].nunique()}')\n"
        "print(f'Frame Range: {df_preds[\"frame\"].min()} -> {df_preds[\"frame\"].max()}')\n"
        "df_preds.head(10)"
    ))

    out_file = "notebooks/01_tracking_experiments.ipynb"
    with open(out_file, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Executing {out_file}...")
    client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": "notebooks/"}})
    client.execute()
    with open(out_file, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Saved: {out_file}")


def create_and_execute_nb02():
    nb = nbf.v4.new_notebook()

    nb.cells.append(nbf.v4.new_markdown_cell(
        "# 02. Academic Evaluation & Physics Metrics\n"
        "**Dataset:** Jülich 2021 (`4D010_w120_l200_h0.txt` Ground Truth vs YOLOv8s+ByteTrack Predictions)\n\n"
        "---\n"
        "### Evaluation Overview\n"
        "1. **CLEAR MOT Metrics:** MOTA, MOTP, IDF1, FP, FN, ID Switches.\n"
        "2. **Crowd Physics Metrics:** Bottleneck Pedestrian Density $\\rho(t)$ and Exit Flow Rate $J(t)$."
    ))

    nb.cells.append(nbf.v4.new_code_cell(
        "%matplotlib inline\n"
        "import os\n"
        "import sys\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n\n"
        "sys.path.append(os.path.abspath('..'))\n"
        "from src.evaluation import (\n"
        "    load_ground_truth,\n"
        "    compute_mot_metrics,\n"
        "    compute_crowd_physics_metrics,\n"
        "    log_experiment_results\n"
        ")\n\n"
        "df_pred = pd.read_csv('../results/predictions_best.csv')\n"
        "f_min, f_max = int(df_pred['frame'].min()), int(df_pred['frame'].max())\n\n"
        "gt_file = '../Data/juelich_2021/trajectories/4D010_w120_l200_h0.txt'\n"
        "df_gt = load_ground_truth(gt_file, frame_start=f_min, frame_end=f_max)\n\n"
        "print(f'Evaluation Range: frames {f_min} to {f_max}')\n"
        "print(f'Ground Truth Records: {len(df_gt)} (Unique IDs: {df_gt[\"id\"].nunique()})')\n"
        "print(f'Prediction Records: {len(df_pred)} (Unique Tracks: {df_pred[\"track_id\"].nunique()})')"
    ))

    nb.cells.append(nbf.v4.new_markdown_cell(
        "### CLEAR MOT Metrics (MOTA, MOTP, IDF1)"
    ))

    nb.cells.append(nbf.v4.new_code_cell(
        "mot_metrics, mot_summary = compute_mot_metrics(\n"
        "    df_gt=df_gt,\n"
        "    df_pred=df_pred,\n"
        "    max_distance_m=1.0,\n"
        "    corridor_x_min=-0.5,\n"
        "    corridor_x_max=2.2\n"
        ")\n\n"
        "for metric, val in mot_metrics.items():\n"
        "    print(f'{metric}: {val}')\n\n"
        "mot_summary[['mota', 'motp', 'idf1', 'num_false_positives', 'num_misses', 'num_switches']]"
    ))

    nb.cells.append(nbf.v4.new_markdown_cell(
        "### Crowd Physics Metrics (Density & Flow Rate)"
    ))

    nb.cells.append(nbf.v4.new_code_cell(
        "physics = compute_crowd_physics_metrics(\n"
        "    df_gt=df_gt,\n"
        "    df_pred=df_pred,\n"
        "    corridor_x_range=(0.0, 2.0),\n"
        "    corridor_y_range=(-0.6, 0.6),\n"
        "    bottleneck_line_x=1.0,\n"
        "    fps=25.0,\n"
        "    window_sec=1.0\n"
        ")\n\n"
        "print(f'Corridor Area: {physics[\"corridor_area_m2\"]} m^2')\n"
        "print(f'Mean Density - GT: {physics[\"mean_density_gt\"]} peds/m^2 | Pred: {physics[\"mean_density_pred\"]} peds/m^2 (MAE: {physics[\"density_mae\"]})')\n"
        "print(f'Mean Flow Rate - GT: {physics[\"mean_flow_gt\"]} peds/s | Pred: {physics[\"mean_flow_pred\"]} peds/s (MAE: {physics[\"flow_mae\"]})')"
    ))

    nb.cells.append(nbf.v4.new_markdown_cell(
        "### Consolidated Experiment Logs"
    ))

    nb.cells.append(nbf.v4.new_code_cell(
        "df_logs = pd.read_csv('../results/experiment_logs.csv')\n"
        "df_logs"
    ))

    out_file = "notebooks/02_evaluation_metrics.ipynb"
    with open(out_file, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Executing {out_file}...")
    client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": "notebooks/"}})
    client.execute()
    with open(out_file, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Saved: {out_file}")


def create_and_execute_nb03():
    nb = nbf.v4.new_notebook()

    nb.cells.append(nbf.v4.new_markdown_cell(
        "# 03. Research Visualizations\n"
        "**Dataset:** Jülich 2021 Bottleneck Dynamics  \n"
        "Visualizations: 2D Spatial Density Heatmap, Exit Flow Rate Over Time, and 2D Trajectory Streamlines."
    ))

    nb.cells.append(nbf.v4.new_code_cell(
        "%matplotlib inline\n"
        "import os\n"
        "import sys\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n\n"
        "sys.path.append(os.path.abspath('..'))\n"
        "from src.evaluation import load_ground_truth, compute_crowd_physics_metrics\n"
        "from src.visualizations import plot_density_heatmap, plot_flow_rate_comparison, plot_trajectory_comparison\n\n"
        "df_pred = pd.read_csv('../results/predictions_best.csv')\n"
        "f_min, f_max = int(df_pred['frame'].min()), int(df_pred['frame'].max())\n"
        "df_gt = load_ground_truth('../Data/juelich_2021/trajectories/4D010_w120_l200_h0.txt', frame_start=f_min, frame_end=f_max)\n\n"
        "physics = compute_crowd_physics_metrics(df_gt, df_pred)\n"
        "flow_df = physics['flow_df']\n"
        "flow_mae = physics['flow_mae']\n\n"
        "print(f'Loaded {len(df_pred)} predictions and {len(df_gt)} ground truth records.')"
    ))

    nb.cells.append(nbf.v4.new_markdown_cell(
        "### 1. 2D Spatial Density Heatmap\n"
        "Spatial distribution of pedestrians approaching and traversing the bottleneck corridor."
    ))

    nb.cells.append(nbf.v4.new_code_cell(
        "fig1 = plot_density_heatmap(\n"
        "    df_gt=df_gt,\n"
        "    df_pred=df_pred,\n"
        "    output_path='../results/plots/density_heatmap.png',\n"
        "    show=True\n"
        ")"
    ))

    nb.cells.append(nbf.v4.new_markdown_cell(
        "### 2. Flow Rate Comparison ($J$)\n"
        "Pedestrian flow rate across the bottleneck exit line over the evaluation interval."
    ))

    nb.cells.append(nbf.v4.new_code_cell(
        "fig2 = plot_flow_rate_comparison(\n"
        "    flow_df=flow_df,\n"
        "    output_path='../results/plots/flow_rate_comparison.png',\n"
        "    mae=flow_mae,\n"
        "    show=True\n"
        ")"
    ))

    nb.cells.append(nbf.v4.new_markdown_cell(
        "### 3. 2D Trajectory Streamlines Comparison\n"
        "Comparison of individual pedestrian paths in the Ground Truth vs ByteTrack predictions."
    ))

    nb.cells.append(nbf.v4.new_code_cell(
        "fig3 = plot_trajectory_comparison(\n"
        "    df_gt=df_gt,\n"
        "    df_pred=df_pred,\n"
        "    output_path='../results/plots/trajectory_comparison.png',\n"
        "    sample_size=12,\n"
        "    show=True\n"
        ")"
    ))

    out_file = "notebooks/03_visualizations.ipynb"
    with open(out_file, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Executing {out_file}...")
    client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": "notebooks/"}})
    client.execute()
    with open(out_file, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Saved: {out_file}")


if __name__ == "__main__":
    print("--- Executing Notebook 01 ---")
    create_and_execute_nb01()

    print("\n--- Executing Notebook 02 ---")
    create_and_execute_nb02()

    print("\n--- Executing Notebook 03 ---")
    create_and_execute_nb03()

    print("\nAll notebooks built and executed.")
