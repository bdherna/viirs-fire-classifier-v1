# Source: 'figures and stuff.ipynb', cell 52
# Figure 12. Reads the yearly prediction CSVs from step 5.
# Changes from the notebook: local paths moved to configs/paths.yaml; some comments and console messages reworded (no logic changes).
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config import path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

PRED_DIR = path('ml_data_dir') / 'models' / '10_features_grouped_stratified_FINAL' / 'predictions'
OUT_PATH = path('figures_dir') / 'conus_monthly_cycle.png'
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
YEARS    = range(2017, 2026)

CAPTION = (
    "Figure X. (a) Model-predicted mean monthly VIIRS detection counts by class across CONUS (2017–2025). "
    "Agriculture fires show a bimodal seasonal pattern peaking in March (pre-planting burns) and "
    "October (post-harvest burns), with minimal activity during the growing season (May–August). "
    "Landscape fires peak sharply in August–September, corresponding to the western US wildfire season "
    "and southeastern prescribed burn season. Static heat source detections remain nearly constant "
    "year-round, with a gradual increase from winter to summer consistent with improved satellite "
    "detection conditions rather than changes in source intensity. The distinct and non-overlapping "
    "seasonal signatures of each class provide independent validation of the model classifications. "
    "(b) Model-predicted annual detection totals (2017–2025). Open circles in panel (b) denote 2017, the model training year."
)

COLORS = {
    'vegetation_fire':    '#229122',
    'agriculture_fire':   '#8B4513',
    'static_heat_source': '#1a1a1a',
}
LABELS = {
    'vegetation_fire':    'Landscape fire',
    'agriculture_fire':   'Agricultural fire',
    'static_heat_source': 'Static heat source',
}
CLASSES = ['vegetation_fire', 'agriculture_fire', 'static_heat_source']
MONTHS  = ['Jan','Feb','Mar','Apr','May','Jun',
           'Jul','Aug','Sep','Oct','Nov','Dec']

print("Loading prediction CSVs...")
frames = []
for year in YEARS:
    p = PRED_DIR / f"predictions_CONUS_{year}_mean_cell.csv"
    if not p.exists():
        print(f"  Missing {year}")
        continue
    df = pd.read_csv(p, low_memory=False,
                     usecols=lambda c: c in ['date','pred_class'])
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['year']  = df['date'].dt.year
    df['month'] = df['date'].dt.month
    frames.append(df)
    print(f"  {year}: {len(df):,}")

all_df = pd.concat(frames, ignore_index=True)
print(f"Total: {len(all_df):,}")

monthly = (all_df.groupby(['year','month','pred_class'])
           .size().reset_index(name='count'))
mean_monthly = (monthly.groupby(['month','pred_class'])['count']
                .mean().reset_index())
pivot = mean_monthly.pivot(index='month', columns='pred_class', values='count').fillna(0)
pivot = pivot.reindex(range(1,13))

annual = (all_df.groupby(['year','pred_class'])
          .size().reset_index(name='count'))

plt.rcParams.update({
    'font.family':     'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size':        20,
})

# Transposed: 2 rows × 1 col
fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 14))
fig.patch.set_facecolor('white')

# -- Panel (a): Mean monthly detections -----------------------
for cls in CLASSES:
    if cls in pivot.columns:
        ax.plot(range(1,13), pivot[cls] / 1000,
                color=COLORS[cls], label=LABELS[cls],
                linewidth=3.0, marker='o', markersize=7)

ax.set_xticks(range(1,13))
ax.set_xticklabels(MONTHS, fontsize=18)
ax.set_ylabel('Mean detections (×1000)', fontsize=20)
ax.set_xlabel('Month', fontsize=20)
ax.tick_params(labelsize=20)
ax.set_xlim(0.5, 12.5)
ax.grid(axis='y', alpha=0.3, linewidth=0.8)

# Add 'a)' inside the top-left corner
ax.text(0.015, 0.95, 'a)', transform=ax.transAxes, 
        fontsize=24, fontweight='bold', va='top', ha='left')

for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(1.0)

# -- Panel (b): Annual totals ----------------------------------
for cls in CLASSES:
    sub = annual[annual['pred_class'] == cls].sort_values('year')
    ax2.plot(sub['year'], sub['count'] / 1000,
             color=COLORS[cls], label=LABELS[cls],
             linewidth=3.0, marker='o', markersize=7)
    row_2017 = sub[sub['year'] == 2017]
    if not row_2017.empty:
        ax2.plot(2017, row_2017['count'].values[0] / 1000,
                 marker='o', markersize=11,
                 markerfacecolor='white',
                 markeredgecolor=COLORS[cls],
                 markeredgewidth=2.0, zorder=5)

ax2.set_xticks(list(YEARS))
ax2.set_xticklabels([str(y) for y in YEARS], rotation=0, ha='center', fontsize=19)
ax2.set_ylabel('Total detections (×1000)', fontsize=21)
ax2.set_xlabel('Year', fontsize=21)
ax2.tick_params(labelsize=20)
ax2.set_ylim(bottom=0)
ax2.grid(axis='y', alpha=0.3, linewidth=0.8)

# Add 'b)' inside the top-left corner
ax2.text(0.015, 0.95, 'b)', transform=ax2.transAxes, 
         fontsize=24, fontweight='bold', va='top', ha='left')

for spine in ax2.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(1.0)

ax2.legend(loc='upper right', fontsize=20, framealpha=0.9, edgecolor='gray')

# Decrease vertical space between plots by reducing h_pad
plt.tight_layout(pad=2.0, h_pad=1.0)

plt.savefig(OUT_PATH, dpi=200, bbox_inches='tight', facecolor='white')
plt.savefig(OUT_PATH.with_suffix('.pdf'), dpi=300, bbox_inches='tight', facecolor='white')
print(f"\nSaved {OUT_PATH}")
print(f"\n--- CAPTION ---\n{CAPTION}")
plt.show()
