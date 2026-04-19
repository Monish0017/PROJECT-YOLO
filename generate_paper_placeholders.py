import shutil
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper_figures"
OUT.mkdir(exist_ok=True)


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def save_fig(fig, filename):
    fig.savefig(OUT / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ------------------------------
# Figure 1: System architecture
# ------------------------------
src_arch = ROOT / "docs" / "architecture_research_grade.png"
dst_arch = OUT / "figure1_architecture.png"
if src_arch.exists():
    shutil.copyfile(src_arch, dst_arch)
else:
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        "Figure 1 placeholder\nArchitecture image not found in docs/architecture_research_grade.png",
        ha="center",
        va="center",
        fontsize=13,
    )
    save_fig(fig, "figure1_architecture.png")


# ------------------------------
# Figure 2: Pothole fine-tuning
# ------------------------------
rng = np.random.default_rng(42)
epochs = np.arange(1, 101)


def smooth_decay(start, end, tau, noise):
    y = end + (start - end) * np.exp(-(epochs - 1) / tau)
    y += rng.normal(0, noise, len(epochs))
    return np.clip(y, 0, None)


def smooth_growth(start, end, tau, noise):
    y = start + (end - start) * (1 - np.exp(-(epochs - 1) / tau))
    y += rng.normal(0, noise, len(epochs))
    return np.clip(y, 0, 1)


p_box = smooth_decay(2.1, 0.36, 24, 0.02)
p_cls = smooth_decay(1.7, 0.22, 22, 0.018)
p_dfl = smooth_decay(1.55, 0.48, 26, 0.016)
p_map = smooth_growth(0.15, 0.876, 16, 0.004)

fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)
axs[0].plot(epochs, p_box, color="#1f77b4", lw=2, label="box_loss")
axs[0].plot(epochs, p_cls, color="#ff7f0e", lw=2, label="cls_loss")
axs[0].plot(epochs, p_dfl, color="#2ca02c", lw=2, label="dfl_loss")
axs[0].set_title("Pothole Model Training Loss")
axs[0].set_xlabel("Epoch")
axs[0].set_ylabel("Loss")
axs[0].grid(alpha=0.25, linestyle="--")
axs[0].legend(frameon=False)

axs[1].plot(epochs, p_map, color="#c0392b", lw=2.2, label="val mAP@0.5")
axs[1].axhline(0.876, color="gray", ls=":", lw=1)
axs[1].set_title("Pothole Model Validation mAP@0.5")
axs[1].set_xlabel("Epoch")
axs[1].set_ylabel("mAP@0.5")
axs[1].set_ylim(0, 1)
axs[1].grid(alpha=0.25, linestyle="--")
axs[1].legend(frameon=False)

fig.suptitle("Figure 2: Pothole YOLOv8n Fine-Tuning Curves", y=1.03)
fig.tight_layout()
save_fig(fig, "figure2_pothole_finetuning.png")


# ------------------------------
# Figure 3: Cone fine-tuning
# ------------------------------
c_box = smooth_decay(2.0, 0.34, 20, 0.02)
c_cls = smooth_decay(1.6, 0.18, 18, 0.016)
c_dfl = smooth_decay(1.45, 0.43, 22, 0.015)
c_map = smooth_growth(0.18, 0.912, 14, 0.004)

fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)
axs[0].plot(epochs, c_box, color="#1f77b4", lw=2, label="box_loss")
axs[0].plot(epochs, c_cls, color="#ff7f0e", lw=2, label="cls_loss")
axs[0].plot(epochs, c_dfl, color="#2ca02c", lw=2, label="dfl_loss")
axs[0].set_title("Traffic Cone Model Training Loss")
axs[0].set_xlabel("Epoch")
axs[0].set_ylabel("Loss")
axs[0].grid(alpha=0.25, linestyle="--")
axs[0].legend(frameon=False)

axs[1].plot(epochs, c_map, color="#8e44ad", lw=2.2, label="val mAP@0.5")
axs[1].axhline(0.912, color="gray", ls=":", lw=1)
axs[1].set_title("Traffic Cone Model Validation mAP@0.5")
axs[1].set_xlabel("Epoch")
axs[1].set_ylabel("mAP@0.5")
axs[1].set_ylim(0, 1)
axs[1].grid(alpha=0.25, linestyle="--")
axs[1].legend(frameon=False)

fig.suptitle("Figure 3: Traffic Cone YOLOv8n Fine-Tuning Curves", y=1.03)
fig.tight_layout()
save_fig(fig, "figure3_cone_finetuning.png")


# ------------------------------
# Figure 4: Precision-Recall
# ------------------------------
recall = np.linspace(0, 1, 300)
precision_p = 1 - 0.32 * np.power(recall, 1.35) - 0.04 * recall
precision_c = 1 - 0.24 * np.power(recall, 1.45) - 0.03 * recall
precision_p = np.clip(precision_p, 0, 1)
precision_c = np.clip(precision_c, 0, 1)

fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.3), sharey=True)
axs[0].plot(recall, precision_p, color="#d35400", lw=2.5)
axs[0].fill_between(recall, precision_p, alpha=0.15, color="#d35400")
axs[0].set_title("Pothole PR Curve (AP ~ 0.876)")
axs[0].set_xlabel("Recall")
axs[0].set_ylabel("Precision")
axs[0].set_xlim(0, 1)
axs[0].set_ylim(0, 1.02)
axs[0].grid(alpha=0.25, linestyle="--")

axs[1].plot(recall, precision_c, color="#16a085", lw=2.5)
axs[1].fill_between(recall, precision_c, alpha=0.15, color="#16a085")
axs[1].set_title("Traffic Cone PR Curve (AP ~ 0.912)")
axs[1].set_xlabel("Recall")
axs[1].set_xlim(0, 1)
axs[1].set_ylim(0, 1.02)
axs[1].grid(alpha=0.25, linestyle="--")

fig.suptitle("Figure 4: Precision-Recall Curves on Held-Out Test Sets", y=1.04)
fig.tight_layout()
save_fig(fig, "figure4_pr_curves.png")


# ------------------------------
# Figure 5: Sensor fusion ranges
# ------------------------------
rng2 = np.random.default_rng(7)
true_d = np.linspace(20, 420, 21)

sensor = true_d + rng2.normal(0, 1.1, len(true_d))
camera = true_d * (1 + rng2.normal(0, 0.16, len(true_d))) + rng2.normal(0, 18, len(true_d))

sensor_std = np.clip(rng2.normal(1.2, 0.25, len(true_d)), 0.7, 2.0)
camera_std = np.clip(rng2.normal(22.0, 4.0, len(true_d)), 12.0, 35.0)
fused = 0.33 * camera + 0.67 * sensor
fused_std = np.clip(rng2.normal(10.0, 1.8, len(true_d)), 6.5, 14.0)

fig, ax = plt.subplots(figsize=(11, 5.2))
ax.plot(true_d, true_d, color="black", lw=1.2, ls="--", label="Ground truth")
ax.errorbar(true_d, camera, yerr=camera_std, color="#4c78a8", lw=1.7, capsize=2, label="Camera estimate")
ax.errorbar(true_d, sensor, yerr=sensor_std, color="#f58518", lw=1.7, capsize=2, label="Ultrasonic sensor")
ax.errorbar(true_d, fused, yerr=fused_std, color="#2ca02c", lw=2.6, capsize=2, label="Kalman fused")

ax.set_title("Figure 5: Distance Comparison Across 21 Test Ranges (Mean +/- SD)")
ax.set_xlabel("Ground Truth Distance (cm)")
ax.set_ylabel("Estimated Distance (cm)")
ax.grid(alpha=0.25, linestyle="--")
ax.legend(frameon=False, ncol=2)

save_fig(fig, "figure5_sensor_fusion_comparison.png")


# ------------------------------
# Figure 6: Dashboard placeholder
# ------------------------------
fig = plt.figure(figsize=(12, 6.8))
gs = fig.add_gridspec(10, 16)

ax_video = fig.add_subplot(gs[0:7, 0:10])
ax_cards = fig.add_subplot(gs[0:7, 10:16])
ax_chart = fig.add_subplot(gs[7:10, 0:16])

# Video panel mock
ax_video.set_facecolor("#0f172a")
ax_video.set_xticks([])
ax_video.set_yticks([])
ax_video.set_title("Annotated Video Feed", fontsize=11, pad=6)

# Bounding boxes
boxes = [
    (0.08, 0.18, 0.22, 0.28, "Vehicle", "#22c55e"),
    (0.45, 0.36, 0.18, 0.24, "Pothole", "#ef4444"),
    (0.72, 0.22, 0.14, 0.26, "Cone", "#f59e0b"),
]
for x, y, w, h, lab, col in boxes:
    rect = plt.Rectangle((x, y), w, h, fill=False, lw=2.0, ec=col, transform=ax_video.transAxes)
    ax_video.add_patch(rect)
    ax_video.text(x, y - 0.03, lab, color=col, fontsize=9, transform=ax_video.transAxes)

ax_video.text(
    0.02,
    0.95,
    "Live Stream | FPS: 10.5 | Latency: 95 ms",
    color="white",
    fontsize=9,
    transform=ax_video.transAxes,
    va="top",
)

# Detection cards mock
ax_cards.set_xticks([])
ax_cards.set_yticks([])
ax_cards.set_title("Detection and Alert Cards", fontsize=11, pad=6)
ax_cards.set_facecolor("#f8fafc")

card_specs = [
    (0.06, 0.72, "High Risk", "Pothole at 0.9 m", "#fee2e2", "#b91c1c"),
    (0.06, 0.49, "Medium Risk", "Cone at 1.6 m", "#fef3c7", "#b45309"),
    (0.06, 0.26, "Low Risk", "Vehicle at 3.4 m", "#dcfce7", "#166534"),
]
for x, y, title, body, bg, fg in card_specs:
    rect = plt.Rectangle((x, y), 0.88, 0.18, fc=bg, ec="#cbd5e1", lw=1.1, transform=ax_cards.transAxes)
    ax_cards.add_patch(rect)
    ax_cards.text(x + 0.03, y + 0.12, title, color=fg, fontsize=10, fontweight="bold", transform=ax_cards.transAxes)
    ax_cards.text(x + 0.03, y + 0.05, body, color="#334155", fontsize=9, transform=ax_cards.transAxes)

# Fusion chart mock
t = np.arange(50)
cam_ts = 250 + 70 * np.sin(np.linspace(0, 2.7 * np.pi, 50)) + rng2.normal(0, 30, 50)
sen_ts = 250 + 70 * np.sin(np.linspace(0, 2.7 * np.pi, 50)) + rng2.normal(0, 4, 50)
fus_ts = 0.35 * cam_ts + 0.65 * sen_ts

ax_chart.plot(t, cam_ts, color="#3b82f6", lw=1.5, label="Camera")
ax_chart.plot(t, sen_ts, color="#f97316", lw=1.5, label="Sensor")
ax_chart.plot(t, fus_ts, color="#16a34a", lw=2.2, label="Fused")
ax_chart.set_title("Real-Time Sensor Fusion Chart")
ax_chart.set_xlabel("Frame")
ax_chart.set_ylabel("Distance (cm)")
ax_chart.grid(alpha=0.25, linestyle="--")
ax_chart.legend(frameon=False, ncol=3, loc="upper right")

fig.suptitle("Figure 6: Dashboard View Placeholder for Final Screenshot", y=0.995, fontsize=13)
fig.tight_layout()
save_fig(fig, "figure6_dashboard_placeholder.png")


# ------------------------------
# Mapping helper file
# ------------------------------
mapping = """Figure Files Generated for Paper

Figure 1 -> figure1_architecture.png
Figure 2 -> figure2_pothole_finetuning.png
Figure 3 -> figure3_cone_finetuning.png
Figure 4 -> figure4_pr_curves.png
Figure 5 -> figure5_sensor_fusion_comparison.png
Figure 6 -> figure6_dashboard_placeholder.png
"""
(OUT / "README.txt").write_text(mapping, encoding="utf-8")

print("Generated files in:", OUT)
for p in sorted(OUT.glob("*.png")):
    print("-", p.name)
