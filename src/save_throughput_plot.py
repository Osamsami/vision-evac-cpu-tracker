"""
Generate and save CPU throughput vs detection recall plot in 300 DPI PNG format.
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df_grid = pd.read_csv("results/model_comparison_grid.csv")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

fig, ax1 = plt.subplots(figsize=(9, 5), dpi=300, constrained_layout=True)

labels = [f"{r['Model']}\n@{r['Resolution']}" for _, r in df_grid.iterrows()]
x = np.arange(len(labels))
width = 0.35

color1 = "#1f77b4"
color2 = "#ff7f0e"

rects1 = ax1.bar(x - width/2, df_grid["CPU FPS"], width, label="CPU FPS", color=color1, edgecolor="k", linewidth=0.8)
ax1.set_ylabel("CPU Throughput (FPS)", color=color1, fontsize=12, fontweight="bold")
ax1.tick_params(axis="y", labelcolor=color1)
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=11)
ax1.set_ylim(0, 13)

# Add value labels
for rect in rects1:
    h = rect.get_height()
    ax1.annotate(f"{h:.2f}",
                 xy=(rect.get_x() + rect.get_width() / 2, h),
                 xytext=(0, 3), textcoords="offset points",
                 ha="center", va="bottom", fontsize=9, fontweight="bold", color=color1)

ax2 = ax1.twinx()
rects2 = ax2.bar(x + width/2, df_grid["Total Detections"], width, label="Total Detections", color=color2, edgecolor="k", linewidth=0.8)
ax2.set_ylabel("Total Detections (Evaluation Window)", color=color2, fontsize=12, fontweight="bold")
ax2.tick_params(axis="y", labelcolor=color2)
ax2.set_ylim(0, 200)

for rect in rects2:
    h = rect.get_height()
    ax2.annotate(f"{int(h)}",
                 xy=(rect.get_x() + rect.get_width() / 2, h),
                 xytext=(0, 3), textcoords="offset points",
                 ha="center", va="bottom", fontsize=9, fontweight="bold", color=color2)

plt.title("CPU Throughput vs Detection Recall Across Model Configurations", fontsize=13, fontweight="bold", pad=12)

# Combined legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", framealpha=0.9)

out_path = "results/plots/cpu_throughput_vs_detection_recall.png"
os.makedirs(os.path.dirname(out_path), exist_ok=True)
fig.savefig(out_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved successfully to: {out_path}")
print(f"File size: {os.path.getsize(out_path)} bytes")

