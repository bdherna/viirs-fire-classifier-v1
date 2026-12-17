# Source: 'LSA graphs and stuff (1).ipynb', cell 274
# Figure 5. Plots importance values transcribed from the final model's validation permutation importance.
# Changes from the notebook: local paths moved to configs/paths.yaml; some comments and console messages reworded (no logic changes).
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config import path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

SAVE_DIR = path('figures_dir')
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# GLOBAL MATPLOTLIB SETTINGS
# ============================================================
TICK_FS   = 24
LABEL_FS  = 26
TITLE_FS  = 28
LEGEND_FS = 22

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Calibri', 'Arial', 'DejaVu Sans'],
    'font.size': TICK_FS,
    'axes.labelsize': LABEL_FS,
    'axes.titlesize': TITLE_FS,
    'xtick.labelsize': TICK_FS,
    'ytick.labelsize': TICK_FS,
    'legend.fontsize': LEGEND_FS,
    'pdf.fonttype': 42,
    'ps.fonttype': 42
})

# ============================================================
# FEATURE SETUP — 10 locked features, readable names + categories
# ============================================================
FEATURES_10 = [
    'is_night',
    'neighboring_detection_count_5year_prior',
    'T5',
    'MeanDT',
    'neighboring_cells_detection_count_prior_year',
    'FRP',
    'neighboring_unique_years_detected_5year_prior',
    'NormFRP',
    'unique_calendar_months_5year_prior',
    'neighboring_unique_calendar_months_5year_prior',
]

READABLE_NAME = {
    'is_night': 'Nighttime detection flag',
    'neighboring_detection_count_5year_prior': 'Neighboring total detection count (5-year prior)',
    'T5': 'Band I5 brightness temperature',
    'MeanDT': 'Background temperature difference (MeanDT)',
    'neighboring_cells_detection_count_prior_year': 'Neighboring detection count (prior year)',
    'FRP': 'Fire radiative power (FRP)',
    'neighboring_unique_years_detected_5year_prior': 'Neighboring unique years with detections (5-year prior)',
    'NormFRP': 'Normalized fire radiative power (NormFRP)',
    'unique_calendar_months_5year_prior': 'Unique calendar months (5-year prior)',
    'neighboring_unique_calendar_months_5year_prior': 'Neighboring unique calendar months (5-year prior)',
}

CATEGORY = {
    'is_night': 'Detection',
    'T5': 'Detection',
    'MeanDT': 'Detection',
    'FRP': 'Detection',
    'NormFRP': 'Detection',
    'neighboring_detection_count_5year_prior': 'Neighbor',
    'neighboring_cells_detection_count_prior_year': 'Neighbor',
    'neighboring_unique_years_detected_5year_prior': 'Neighbor',
    'neighboring_unique_calendar_months_5year_prior': 'Neighbor',
    'unique_calendar_months_5year_prior': 'Focal',
}

color_map = {
    'Focal': '#377EB8',
    'Neighbor': '#FF7F00',
    'Detection': "#676967"
}

legend_patches = [
    mpatches.Patch(facecolor=color_map['Focal'], edgecolor='black', linewidth=1.5, label='Focal cell history'),
    mpatches.Patch(facecolor=color_map['Neighbor'], edgecolor='black', linewidth=1.5, label='Neighbor cell history'),
    mpatches.Patch(facecolor=color_map['Detection'], edgecolor='black', linewidth=1.5, label='Radiometric')
]

# Raw values from the final 10-feature model (permutation importance on the
# validation set, Macro F1 scoring, n_repeats=10) -- no recomputation needed
GINI = {
    'is_night': 0.085853,
    'neighboring_detection_count_5year_prior': 0.137463,
    'T5': 0.035561,
    'MeanDT': 0.090434,
    'neighboring_cells_detection_count_prior_year': 0.096356,
    'FRP': 0.053046,
    'neighboring_unique_years_detected_5year_prior': 0.088501,
    'NormFRP': 0.054358,
    'unique_calendar_months_5year_prior': 0.219203,
    'neighboring_unique_calendar_months_5year_prior': 0.139225,
}
PERM = {
    'is_night': 0.173527,
    'neighboring_detection_count_5year_prior': 0.035712,
    'T5': 0.039500,
    'MeanDT': 0.025328,
    'neighboring_cells_detection_count_prior_year': 0.020286,
    'FRP': 0.026306,
    'neighboring_unique_years_detected_5year_prior': 0.025589,
    'NormFRP': 0.006047,
    'unique_calendar_months_5year_prior': 0.169232,
    'neighboring_unique_calendar_months_5year_prior': 0.025499,
}
gini_raw = [GINI[f] for f in FEATURES_10]
perm_raw = [PERM[f] for f in FEATURES_10]

features_raw = [READABLE_NAME[f] for f in FEATURES_10]
categories_raw = [CATEGORY[f] for f in FEATURES_10]

# --- Prep data for Gini (sorted) ---
data_gini = list(zip(features_raw, gini_raw, categories_raw))
data_gini.sort(key=lambda x: x[1])
feat_gini = [x[0] for x in data_gini]
val_gini = [x[1] for x in data_gini]
cat_gini = [x[2] for x in data_gini]
colors_gini = [color_map[c] for c in cat_gini]

# --- Prep data for Permutation (sorted) ---
data_perm = list(zip(features_raw, perm_raw, categories_raw))
data_perm.sort(key=lambda x: x[1])
feat_perm = [x[0] for x in data_perm]
val_perm = [x[1] for x in data_perm]
cat_perm = [x[2] for x in data_perm]
colors_perm = [color_map[c] for c in cat_perm]


# ============================================================
# 1. FIGURE: PERMUTATION IMPORTANCE (Standalone)
# ============================================================
fig1, ax1 = plt.subplots(figsize=(18, 11))
y_perm = np.arange(len(feat_perm))

ax1.barh(y_perm, val_perm, height=0.6, color=colors_perm, edgecolor='black', linewidth=1.5)
ax1.set_yticks(y_perm)
ax1.set_yticklabels(feat_perm, fontsize=TICK_FS)
ax1.set_xlabel('Permutation Importance (Validation Macro F1 Decrease)', fontsize=LABEL_FS, labelpad=15)
ax1.set_xlim(0, max(val_perm) * 1.15)
ax1.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
ax1.grid(True, axis='x', alpha=0.4, linestyle='--')
ax1.set_axisbelow(True)

ax1.legend(handles=legend_patches, loc='lower right', frameon=True,
           fancybox=True, edgecolor='black', borderpad=0.8, fontsize=LEGEND_FS)

plt.tight_layout()
path_perm = SAVE_DIR / 'permutation_importance_color_coded_10feat.pdf'
fig1.savefig(path_perm, format='pdf', bbox_inches='tight', facecolor='white', dpi=300)
fig1.savefig(path_perm.with_suffix('.png'), bbox_inches='tight', facecolor='white', dpi=300)
print(f"\nSaved {path_perm.name} (and .png)")
plt.show()


# ============================================================
# 2. FIGURE: GINI AND PERMUTATION (Side-by-Side)
# ============================================================
fig2, (ax_g, ax_p) = plt.subplots(1, 2, figsize=(32, 12), gridspec_kw={'wspace': 0.65})

ax_g.barh(np.arange(len(feat_gini)), val_gini, height=0.6, color=colors_gini, edgecolor='black', linewidth=1.5)
ax_g.set_yticks(np.arange(len(feat_gini)))
ax_g.set_yticklabels(feat_gini, fontsize=TICK_FS)
ax_g.set_xlabel('Gini Importance (MDI)', fontsize=LABEL_FS, labelpad=15)
ax_g.set_xlim(0, max(val_gini) * 1.15)
ax_g.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
ax_g.grid(True, axis='x', alpha=0.4, linestyle='--')
ax_g.set_axisbelow(True)
ax_g.set_title('a) Gini Impurity', loc='left', fontweight='bold', pad=15, fontsize=TITLE_FS)

ax_p.barh(y_perm, val_perm, height=0.6, color=colors_perm, edgecolor='black', linewidth=1.5)
ax_p.set_yticks(y_perm)
ax_p.set_yticklabels(feat_perm, fontsize=TICK_FS)
ax_p.set_xlabel('Permutation Importance (Validation Macro F1 Decrease)', fontsize=LABEL_FS, labelpad=15)
ax_p.set_xlim(0, max(val_perm) * 1.15)
ax_p.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
ax_p.grid(True, axis='x', alpha=0.4, linestyle='--')
ax_p.set_axisbelow(True)
ax_p.set_title('b) Permutation Importance', loc='left', fontweight='bold', pad=15, fontsize=TITLE_FS)

ax_p.legend(handles=legend_patches, loc='lower right', frameon=True,
           fancybox=True, edgecolor='black', borderpad=0.8, fontsize=LEGEND_FS)

plt.tight_layout()
path_side = SAVE_DIR / 'importance_side_by_side_10feat.pdf'
fig2.savefig(path_side, format='pdf', bbox_inches='tight', facecolor='white', dpi=300)
fig2.savefig(path_side.with_suffix('.png'), bbox_inches='tight', facecolor='white', dpi=300)
print(f"Saved {path_side.name} (and .png)")
plt.show()
