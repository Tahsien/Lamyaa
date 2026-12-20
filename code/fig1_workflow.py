import os, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
os.makedirs("figures", exist_ok=True)
fig, ax = plt.subplots(figsize=(7.0, 1.55)); ax.set_xlim(0, 100); ax.set_ylim(0, 22); ax.axis("off")
boxes = [(1, "WDBC dataset\n569 cases, 30 features\nmalignant = 1"),
         (26, "Stratified 70/30 split\n(seed 42): 398 development\n171 locked test"),
         (51, "Development-only\n5-fold CV; preprocessing\nin pipeline; tune LR, RF, SVM"),
         (76, "Score locked test once:\nAUC, AP, Brier, calibration,\nconfusion counts, DCA")]
for x, t in boxes:
    ax.add_patch(FancyBboxPatch((x, 9), 22.5, 11.5, boxstyle="round,pad=0.3,rounding_size=1.2", fc="#e8f0f7", ec="#2f5f8a", lw=1))
    ax.text(x + 11.25, 14.75, t, ha="center", va="center", fontsize=6.3)
for x in (24, 49, 74):
    ax.annotate("", xy=(x + 1.8, 14.75), xytext=(x - 0.2, 14.75), arrowprops=dict(arrowstyle="->", color="#2f5f8a", lw=1.1))
ax.add_patch(FancyBboxPatch((26, 0.6), 72.5, 5.6, boxstyle="round,pad=0.3,rounding_size=1.0", fc="#fdf3e6", ec="#b5761e", lw=1, ls="--"))
ax.text(62.25, 3.4, "Stability check: whole procedure repeated on 100 further stratified splits with re-tuning",
        ha="center", va="center", fontsize=6.3)
fig.savefig("figures/fig1_workflow.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig("figures/fig1_workflow.png", dpi=200, bbox_inches="tight")
