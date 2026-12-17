# Source: 'LSA graphs and stuff (1).ipynb', cell 276
# Figure 7. Plots confusion-matrix counts transcribed from scripts/08_detection_vs_cell_test.py output.
# Extracted verbatim; only hardcoded local paths were replaced with configs/paths.yaml lookups.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config import path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from pathlib import Path
from mpl_toolkits.axes_grid1 import make_axes_locatable

SAVE_DIR = path('figures_dir')
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# FONT SIZES -- all 1.25x the previous version (per JR)
# ============================================================
TICK_FS  = 28   # was 22
LABEL_FS = 33   # was 26
TITLE_FS = 35   # was 28
CELL_FS  = 33   # was 26 (in-cell counts and percentages)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': TICK_FS,
    'axes.labelsize': LABEL_FS,
    'axes.titlesize': TITLE_FS,
    'xtick.labelsize': TICK_FS,
    'ytick.labelsize': TICK_FS,
    'legend.fontsize': TICK_FS,
    'pdf.fonttype': 42,
    'ps.fonttype': 42
})

# ============================================================
# DATA — order: [Vegetation (Landscape), Agriculture, Static]
# Final 10-feature model, grouped+stratified split, TEST SET
# (from section33_aggregation_comparison.py output)
# ============================================================
classes = ['Landscape\nfire', 'Agricultural\nfire', 'Static heat\nsource']

# Detection-level confusion matrix (rows=true, cols=pred)
det_cm = np.array([
    [40102,  4173,   239],
    [ 1819, 10994,   822],
    [  376,   853, 11358],
])

# Cell-level (post-aggregation) confusion matrix
cell_cm = np.array([
    [42358,  2074,    82],
    [ 1815, 11078,   742],
    [  442,   721, 11424],
])


# ============================================================
# HELPER PLOTTING FUNCTION
# ============================================================
def plot_confusion_matrix(ax, cm, title):
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues',
                   vmin=0, vmax=1, aspect='equal')
    ax.grid(False)

    for i in range(3):
        for j in range(3):
            count = cm[i, j]
            pct = cm_norm[i, j] * 100
            color = 'white' if cm_norm[i, j] > 0.55 else 'black'
            count_str = f'{count:,}' if count >= 1000 else str(count)
            ax.text(j, i, f'{count_str}\n({pct:.1f}%)',
                    ha='center', va='center', fontsize=CELL_FS,
                    fontweight='bold' if i == j else 'normal',
                    color=color)

    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(classes, fontsize=TICK_FS)
    ax.set_yticklabels(classes, fontsize=TICK_FS)
    ax.set_xlabel('Predicted label', fontsize=LABEL_FS, labelpad=12)
    ax.set_ylabel('True label', fontsize=LABEL_FS, labelpad=12)
    ax.set_title(title, fontweight='bold', pad=20, fontsize=TITLE_FS)
    return im


def add_colorbar(im, ax):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.2)
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label('Recall (row-normalized)', fontsize=LABEL_FS, labelpad=15)
    cbar.ax.tick_params(labelsize=TICK_FS)
    return cbar


# ============================================================
# FIGURES: CONFUSION MATRICES (standalone + combined)
# Figure sizes enlarged slightly so the bigger text fits in the cells
# ============================================================
fig_det, ax_det = plt.subplots(figsize=(14, 12))
im_det = plot_confusion_matrix(ax_det, det_cm, '')
add_colorbar(im_det, ax_det)
path_det = SAVE_DIR / 'confusion_matrix_detection_standalone.pdf'
fig_det.savefig(path_det, format='pdf', bbox_inches='tight', facecolor='white', dpi=300)
fig_det.savefig(path_det.with_suffix('.png'), format='png', bbox_inches='tight', facecolor='white', dpi=300)

fig_cell, ax_cell = plt.subplots(figsize=(14, 12))
im_cell = plot_confusion_matrix(ax_cell, cell_cm, '')
add_colorbar(im_cell, ax_cell)
path_cell = SAVE_DIR / 'confusion_matrix_cell_standalone.pdf'
fig_cell.savefig(path_cell, format='pdf', bbox_inches='tight', facecolor='white', dpi=300)
fig_cell.savefig(path_cell.with_suffix('.png'), format='png', bbox_inches='tight', facecolor='white', dpi=300)

fig_comb, (ax1, ax2) = plt.subplots(1, 2, figsize=(30, 14))
im1 = plot_confusion_matrix(ax1, det_cm, 'a) Detection-level classification')
im2 = plot_confusion_matrix(ax2, cell_cm, 'b) Cell-level classification')

plt.subplots_adjust(bottom=0.15, wspace=0.40, left=0.08, right=0.83)

cbar_ax = fig_comb.add_axes([0.87, 0.15, 0.015, 0.73])
cbar_comb = fig_comb.colorbar(im2, cax=cbar_ax)
cbar_comb.set_label('Recall (row-normalized)', fontsize=LABEL_FS, labelpad=15)
cbar_comb.ax.tick_params(labelsize=TICK_FS)

path_comb = SAVE_DIR / 'confusion_matrices_combined.pdf'
fig_comb.savefig(path_comb, format='pdf', bbox_inches='tight', facecolor='white', dpi=300)
fig_comb.savefig(path_comb.with_suffix('.png'), format='png', bbox_inches='tight', facecolor='white', dpi=300)

print(f"\n{'='*80}")
print(f"  MODEL: 10_features_grouped_stratified_FINAL (TEST SET)")
print(f"  Class order: Vegetation (Landscape) -> Agricultural -> Static")
print(f"{'='*80}")
print(f"  Saved 3 figures (6 files) to: {SAVE_DIR}\n")

plt.show()
