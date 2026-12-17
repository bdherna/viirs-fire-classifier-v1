# Source: figure6_fixed.py from the author's working folder (2026-12-03); writes 10_feature_model_attributes_overall_fixed.pdf/.png
# Figure 6. Rebuilds the 2017 training matrix, so it needs the labeled 2017 parquet.
# Changes from the notebook: local paths moved to configs/paths.yaml; some comments and console messages reworded (no logic changes).
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config import path
from viirs_fire_classifier_clean import RasterCellFireModel

import os
import textwrap
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

from viirs_fire_classifier_clean import RasterCellFireModel

sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 19,
    'pdf.fonttype': 42,
    'ps.fonttype': 42
})

# -----------------------------------------------
# Output Configuration
# -----------------------------------------------
OUT_DIR = str(path('figures_dir'))
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------------------------
# Sentence-Case Display Names -- 10 locked features
# (matching Table 2's official feature naming convention)
# -----------------------------------------------
DISPLAY_NAMES = {
    'unique_calendar_months_5year_prior':               'Focal cell unique calendar months (5-year prior)',
    'neighboring_unique_calendar_months_5year_prior':   'Neighboring cell unique calendar months (5-year prior)',
    'neighboring_unique_years_detected_5year_prior':    'Neighboring cell years with detections (5-year prior)',
    'neighboring_detection_count_5year_prior':          'Neighboring cell total detection count (5-year prior)',
    'neighboring_cells_detection_count_prior_year':     'Neighboring cell total detections (1-year prior)',
    'FRP':                                              'Fire radiative power (FRP)',
    'NormFRP':                                          'Normalized FRP',
    'T5':                                               'Band I5 brightness temperature',
    'MeanDT':                                           'Background temperature difference (MeanDT)',   # FIX: "Mean DT" -> "MeanDT" (matches Table 2 and text)
    'is_night':                                         'Nighttime detection flag',
}

# Y-axis units, printed on every panel's y-axis label
# FIX: panels B-E show the mean per neighboring cell, so their y-axis labels say so
UNITS = {
    'unique_calendar_months_5year_prior':             'Months',
    'neighboring_unique_calendar_months_5year_prior': 'Mean months\nper neighboring cell',
    'neighboring_unique_years_detected_5year_prior':  'Mean years\nper neighboring cell',
    'neighboring_detection_count_5year_prior':        'Mean detections\nper neighboring cell',
    'neighboring_cells_detection_count_prior_year':   'Mean detections\nper neighboring cell',
    'FRP':                                            'MW',
    'NormFRP':                                        'MW / km²',
    'T5':                                             'K',
    'MeanDT':                                         'K',
    'is_night':                                       'Fraction nighttime',
}

TARGET_CELL_FEATURES = ['unique_calendar_months_5year_prior']
NEIGHBORING_FEATURES = [
    'neighboring_unique_calendar_months_5year_prior',
    'neighboring_unique_years_detected_5year_prior',
    'neighboring_detection_count_5year_prior',
    'neighboring_cells_detection_count_prior_year',
]

TEN_FEAT_SUBSET = list(DISPLAY_NAMES.keys())

# -----------------------------------------------
# Class Config
# -----------------------------------------------
CLASS_ORDER = ["vegetation_fire", "agriculture_fire", "static_heat_source"]
CLASS_SHORT_MAP = {
    'vegetation_fire':    'L',
    'agriculture_fire':   'A',
    'static_heat_source': 'S',
}
PRESENT_ORDER_SHORT = ['L', 'A', 'S']

GROUP_COLORS = {
    'target': '#1f77b4',
    'neighboring': '#ff7f0e',
    'detection': '#7f7f7f'
}

TICK_FS     = 19
ANNOT_FS    = 19
LEGEND_FS   = 19
TITLE_FS    = 21
LABEL_FS    = 19
SUPTITLE_FS = 25

# -----------------------------------------------
# Build df_plot from the 2017 labeled training data
# -----------------------------------------------
print("Loading 2017 labeled training data...")
model = RasterCellFireModel(year=2017)
X, y, full_df = model.prepare_training_data(feature_columns=TEN_FEAT_SUBSET)

df_plot = X[TEN_FEAT_SUBSET].copy()
df_plot["class"] = full_df["classification"].values
df_plot = df_plot[df_plot["class"].isin(CLASS_ORDER)].dropna()

df_plot["class_short"] = df_plot["class"].map(CLASS_SHORT_MAP)
df_plot["is_night"] = df_plot["is_night"].astype(int)

# Panels B-E are stored as sums over the 8 surrounding cells;
# divide by 8 so they show the mean per neighboring cell (as stated in the caption).
N_NEIGHBORS = 8
df_plot[NEIGHBORING_FEATURES] = df_plot[NEIGHBORING_FEATURES] / N_NEIGHBORS

# -----------------------------------------------
# Print summary statistics (medians, IQR, 5th-95th per class per feature)
# -----------------------------------------------
def print_caption_stats(df, features_list):
    print("\n" + "=" * 90)
    print("SUMMARY STATISTICS FOR CAPTION WRITING")
    print("=" * 90)

    for i, feat in enumerate(features_list):
        panel_letter = chr(65 + i)
        label = DISPLAY_NAMES.get(feat, feat)
        unit = UNITS.get(feat, '').replace('\n', ' ')
        category = ('Focal cell' if feat in TARGET_CELL_FEATURES
                    else 'Neighboring cell' if feat in NEIGHBORING_FEATURES
                    else 'Detection')

        print(f"\nPanel {panel_letter}) {label} [{unit}] -- {category}-level")

        if feat == 'is_night':
            for cls in PRESENT_ORDER_SHORT:
                frac = df[df['class_short'] == cls][feat].mean()
                print(f"    {cls}: nighttime fraction = {frac:.2f} ({frac*100:.0f}%)")
        else:
            for cls in PRESENT_ORDER_SHORT:
                vals = df[df['class_short'] == cls][feat]
                print(f"    {cls}: median={vals.median():.2f} | IQR=[{vals.quantile(0.25):.2f}, {vals.quantile(0.75):.2f}] | "
                      f"5th-95th=[{vals.quantile(0.05):.2f}, {vals.quantile(0.95):.2f}]")

    print("\n" + "-" * 90)
    print("CROSS-CLASS COMPARISON (median ranking per feature, high -> low)")
    print("-" * 90)
    for i, feat in enumerate(features_list):
        panel_letter = chr(65 + i)
        if feat == 'is_night':
            medians = {cls: df[df['class_short'] == cls][feat].mean() for cls in PRESENT_ORDER_SHORT}
        else:
            medians = {cls: df[df['class_short'] == cls][feat].median() for cls in PRESENT_ORDER_SHORT}
        ranked = sorted(medians.items(), key=lambda kv: kv[1], reverse=True)
        ranked_str = " > ".join([f"{cls} ({val:.2f})" for cls, val in ranked])
        print(f"  Panel {panel_letter} ({DISPLAY_NAMES.get(feat, feat)}): {ranked_str}")

    print("\n" + "=" * 90 + "\n")


print_caption_stats(df_plot, TEN_FEAT_SUBSET)

# Check: static-source 95th percentiles for panels B and C.
# Earlier versions of Figure 6 had upper whiskers of about 9 (B) and 4.4 (C).
s = df_plot[df_plot['class_short'] == 'S']
print("CHECK  S 95th pct, panel B:", round(s['neighboring_unique_calendar_months_5year_prior'].quantile(0.95), 2),
      "| panel C:", round(s['neighboring_unique_years_detected_5year_prior'].quantile(0.95), 2))


# -----------------------------------------------
# Core Plotting Function: 2 columns x 5 rows, units on y-axis
# -----------------------------------------------
def plot_overall_features(df, features_list, fig_title, save_filename):
    n_features = len(features_list)
    ncols = 2
    nrows = int(np.ceil(n_features / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(13, nrows * 4.8))
    axes = axes.flatten()

    for i, feat in enumerate(features_list):
        ax = axes[i]
        panel_letter = chr(65 + i)

        if feat in TARGET_CELL_FEATURES: box_color = GROUP_COLORS['target']
        elif feat in NEIGHBORING_FEATURES: box_color = GROUP_COLORS['neighboring']
        else: box_color = GROUP_COLORS['detection']

        wrapped_name = "\n".join(textwrap.wrap(DISPLAY_NAMES.get(feat, feat), width=38))
        unit_label = UNITS.get(feat, '')

        if feat == 'is_night':
            night_frac = df.groupby("class_short")["is_night"].mean().reindex(PRESENT_ORDER_SHORT)

            x_pos = np.arange(len(PRESENT_ORDER_SHORT))
            bars = ax.bar(x_pos, night_frac, width=0.5, color=GROUP_COLORS['detection'], edgecolor='black')

            for bar, h in zip(bars, night_frac):
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.01, f'{h:.2f}', ha='center', va='bottom', fontsize=ANNOT_FS, fontweight='bold')

            ax.set_xticks(x_pos)
            ax.set_xticklabels(PRESENT_ORDER_SHORT, fontsize=TICK_FS)
            ax.set_ylim(0, 1.1)
        else:
            data = [df[df['class_short'] == cls][feat].values for cls in PRESENT_ORDER_SHORT]
            # FIX: 'labels' was renamed 'tick_labels' in Matplotlib 3.9 (removes the deprecation warning)
            bp = ax.boxplot(data, tick_labels=PRESENT_ORDER_SHORT, whis=(5, 95), showfliers=False,
                            patch_artist=True, medianprops=dict(color='black', linewidth=1.5))
            for patch in bp['boxes']:
                patch.set_facecolor(box_color)
                patch.set_edgecolor('black')
            ax.tick_params(axis='x', labelsize=TICK_FS)

        ax.set_ylabel(unit_label, fontsize=LABEL_FS)
        ax.tick_params(axis='y', labelsize=TICK_FS)
        ax.set_title(f"{panel_letter}) {wrapped_name}", fontsize=TITLE_FS, fontweight='bold', loc='left', pad=6)
        ax.set_xlabel('')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    fig.suptitle(fig_title, fontsize=SUPTITLE_FS, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98], h_pad=2.0, w_pad=2.0)

    save_path = os.path.join(OUT_DIR, save_filename)
    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), format='png', bbox_inches='tight', dpi=300)
    print(f"Saved -> {save_path}")


# ============================================================
# EXECUTE PLOT
# ============================================================
plot_overall_features(
    df=df_plot,
    features_list=TEN_FEAT_SUBSET,
    fig_title="",
    save_filename="10_feature_model_attributes_overall_fixed.pdf"
)

plt.show()
