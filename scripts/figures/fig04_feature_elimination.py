# Source: 'LSA graphs and stuff (1).ipynb', cell 247
# Figure 4. Plots values transcribed from the step-02 elimination sweep and step-03/04 tuned scores.
# Changes from the notebook: local paths moved to configs/paths.yaml; some comments and console messages reworded (no logic changes).
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config import path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from pathlib import Path

# ============================================================
# GLOBAL SETTINGS
# ============================================================
SAVE_DIR = path('figures_dir')
SAVE_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family':     'sans-serif',
    'font.sans-serif': ['Calibri', 'Arial', 'DejaVu Sans'],
    'font.size':        26,
    'axes.labelsize':   28,
    'axes.titlesize':   28,
    'xtick.labelsize':  22,
    'ytick.labelsize':  22,
    'legend.fontsize':  22,
    'pdf.fonttype':     42,
    'ps.fonttype':      42,
})

# ============================================================
# DATA SETUP
# ============================================================
n_features = [16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4]

train_accuracy = [0.9731, 0.9716, 0.9716, 0.9712, 0.9715, 0.9705, 0.9709, 0.9712, 0.9674, 0.9642, 0.9635, 0.9513, 0.9427]
val_accuracy   = [0.9152, 0.9142, 0.9147, 0.9129, 0.9141, 0.9125, 0.9149, 0.9045, 0.8967, 0.8918, 0.8916, 0.8781, 0.8588]

static_f1s = [0.9066, 0.9050, 0.9056, 0.9020, 0.9055, 0.8994, 0.9055, 0.8816, 0.8618, 0.8487, 0.8500, 0.8412, 0.8156]
veg_f1s    = [0.9558, 0.9553, 0.9553, 0.9548, 0.9547, 0.9550, 0.9552, 0.9540, 0.9494, 0.9476, 0.9473, 0.9337, 0.9180]
ag_f1s     = [0.7938, 0.7922, 0.7936, 0.7899, 0.7930, 0.7899, 0.7951, 0.7667, 0.7580, 0.7518, 0.7493, 0.7285, 0.7098]

# ============================================================
# FIGURE: 2-panel vertical layout
# ============================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 16), sharex=True,
                             gridspec_kw={'hspace': 0.16, 'bottom': 0.08, 'top': 0.95, 'left': 0.14, 'right': 0.95})

# --- Panel a: Training and Validation Accuracy -------
ax1.plot(n_features, train_accuracy, 's-', color='#e74c3c', linewidth=3.5,
         markersize=11, label='Training accuracy', zorder=4)
ax1.plot(n_features, val_accuracy,  'd-', color='#2166AC', linewidth=3.5,
         markersize=11, label='Validation accuracy', zorder=4)

ax1.axvline(x=10, color='gray', linewidth=2, linestyle='--', alpha=0.5, zorder=3, label='Selected model')

# Tuned config, locked at 10 features (max_depth=15, min_samples_leaf=12)
tuned_train_acc = 0.9391
tuned_val_acc = 0.9142
ax1.scatter([10], [tuned_train_acc], marker='*', s=500, color='black', zorder=6, label='Tuned (train)')
ax1.scatter([10], [tuned_val_acc], marker='*', s=500, color='#e74c3c', edgecolor='black', linewidth=1.2, zorder=6, label='Tuned (val)')

ax1.set_ylabel('Accuracy')
ax1.set_ylim(0.82, 1.00)
ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
ax1.legend(loc='lower left', frameon=True, facecolor='white', edgecolor='none', framealpha=0.9)
ax1.grid(True, alpha=0.3)
ax1.set_title('a) Training and validation accuracy', loc='left', fontweight='bold', pad=10)


# --- Panel b: Per-class F1 Scores ---------------------------
if static_f1s is not None and veg_f1s is not None and ag_f1s is not None:
    ax2.plot(n_features, veg_f1s,    color='#228B22', linewidth=3.5, marker='o',
             markersize=11, label='Landscape fire', zorder=4)
    ax2.plot(n_features, static_f1s, color='black',   linewidth=3.5, marker='s',
             markersize=11, label='Static heat source', zorder=4)
    ax2.plot(n_features, ag_f1s,     color='#A0522D', linewidth=3.5, marker='D',
             markersize=11, label='Agricultural fire', zorder=4)
    ax2.legend(loc='lower left', bbox_to_anchor=(0.02, 0.38), frameon=True, facecolor='white', edgecolor='none', framealpha=0.9)
else:
    ax2.text(0.5, 0.5, 'Per-class F1 by feature count not yet computed\nfor the leak-free pipeline — see note',
              ha='center', va='center', transform=ax2.transAxes, fontsize=20, color='gray')

ax2.axvline(x=10, color='gray', linewidth=2, linestyle='--', alpha=0.5, zorder=3)

ax2.set_xlabel('Number of features')
ax2.set_ylabel('F1 score')
ax2.set_xticks(n_features)
ax2.invert_xaxis()  # 16 features on left -> 4 features on right
ax2.set_ylim(0.69, 0.98)
ax2.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
ax2.grid(True, alpha=0.3)
ax2.set_title('b) Per-class F1 score', loc='left', fontweight='bold', pad=10)

# Save combined vertical figure
path_pdf = SAVE_DIR / 'grouped_stratified_elimination_results_vertical2.pdf'
path_png = SAVE_DIR / 'grouped_stratified_elimination_results_vertical2.png'
fig.savefig(path_pdf, format='pdf', bbox_inches='tight', facecolor='white', dpi=300)
fig.savefig(path_png, format='png', bbox_inches='tight', facecolor='white', dpi=300)

print(f"Saved {path_pdf}")
print(f"Saved {path_png}")
plt.show()
