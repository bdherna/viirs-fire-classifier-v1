# Source: 'deployment script agri 2026 (1).ipynb', cell 38
# Figure 3. Rebuilds the 16-feature training matrix, so it needs the labeled 2017 parquet.
# Changes from the notebook: local paths moved to configs/paths.yaml; some comments and console messages reworded (no logic changes).
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config import path
from viirs_fire_classifier_clean import RasterCellFireModel

import numpy as np
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path

matplotlib.rcParams.update({
    'font.family':     'sans-serif',
    'font.sans-serif': ['Calibri', 'Arial', 'DejaVu Sans'],
    'font.size':        16,
})

# ============================================
# BUILD TRAINING DATA
# ============================================
m = RasterCellFireModel(year=2017, tile="CONUS", cell_aggregator="median")
X, y, df_cells = m.prepare_training_data()

# ============================================
# ALL 16 FEATURES
# ============================================
features_16 = [
    'detection_count_year_prior',
    'detection_count_5year_prior',
    'months_detected_5year_prior',
    'unique_calendar_months_5year_prior',
    'unique_years_detected_5year_prior',
    'neighboring_cells_detection_count_prior_year',
    'neighboring_months_detected_5year_prior',
    'neighboring_detection_count_5year_prior',
    'neighboring_unique_calendar_months_5year_prior',
    'neighboring_unique_years_detected_5year_prior',
    'FRP', 'NormFRP', 'MeanDT', 'T4', 'T5', 'is_night',
]

short_map = {
    'detection_count_year_prior':                        'Total Det. (1 yr)',
    'detection_count_5year_prior':                       'Total Det. (5 yr)',
    'months_detected_5year_prior':                       'Months Detected (5 yr)',
    'unique_calendar_months_5year_prior':                'Unique Cal. Months (5 yr)',
    'unique_years_detected_5year_prior':                 'Years Detected (5 yr)',
    'neighboring_cells_detection_count_prior_year':      'Nbr Total Det. (1 yr)',
    'neighboring_months_detected_5year_prior':           'Nbr Months Detected (5 yr)',
    'neighboring_detection_count_5year_prior':           'Nbr Total Det. (5 yr)',
    'neighboring_unique_calendar_months_5year_prior':    'Nbr Unique Cal. Months (5 yr)',
    'neighboring_unique_years_detected_5year_prior':     'Nbr Years Detected (5 yr)',
    'FRP':      'Fire Radiative Power',
    'NormFRP':  'Normalized FRP',
    'MeanDT':   'Background Temp. Difference',
    'T4':       'Band I4 Brightness Temp.',
    'T5':       'Band I5 Brightness Temp.',
    'is_night': 'Nighttime Flag',
}

available   = [f for f in features_16 if f in X.columns]
Xn          = (
    X[available]
    .select_dtypes(include=[np.number])
    .replace([np.inf, -np.inf], np.nan)
    .dropna()
)
short_names = [short_map.get(c, c) for c in Xn.columns]
print(f"Features: {len(available)} of 16 found")
print(f"Samples:  {len(Xn):,}")

# ============================================
# CORRELATION MATRIX
# ============================================
corr       = Xn.corr()
mask_upper = np.triu(np.ones_like(corr, dtype=bool), k=1)

# ============================================
# FIGURE
# ============================================
fig, ax = plt.subplots(figsize=(24, 22), layout='tight')

sns.heatmap(
    corr,
    mask=mask_upper,
    cmap='RdBu_r',
    center=0,
    vmin=-1, vmax=1,
    square=True,
    linewidths=0.4,
    linecolor='white',
    annot=True,
    fmt='.2f',
    annot_kws={'size': 20, 'weight': 'bold'},
    cbar_kws={'shrink': 0.75, 'aspect': 30},
    xticklabels=short_names,
    yticklabels=short_names,
    ax=ax,
)

# Colorbar
cbar = ax.collections[0].colorbar
cbar.set_label('Pearson Correlation', fontsize=20, labelpad=15)
cbar.ax.tick_params(labelsize=18)

# Tick labels
ax.tick_params(axis='x', labelsize=18)
ax.tick_params(axis='y', labelsize=18)
plt.setp(ax.get_xticklabels(), ha='right', rotation_mode='anchor', rotation=45)
plt.setp(ax.get_yticklabels(), rotation=0)

#ax.set_title('Pearson Correlation Matrix — 16 Candidate Features',
             #ontsize=26, fontweight='bold', pad=20)

# ============================================
# SAVE
# ============================================
output_dir = path('figures_dir')
output_dir.mkdir(parents=True, exist_ok=True)
save_path  = output_dir / 'correlation_matrix_16feat.pdf'
fig.savefig(save_path, format='pdf', bbox_inches='tight', facecolor='white')
print(f"Saved {save_path}")
plt.show()

# ============================================
# HIGH-CORRELATION PAIRS
# ============================================
THRESHOLD = 0.7
pairs = (
    corr.where(~np.triu(np.ones_like(corr, dtype=bool)))
    .stack()
    .reset_index()
)
pairs.columns    = ['Feature A', 'Feature B', 'Correlation']
pairs['abs_corr'] = pairs['Correlation'].abs()
high_corr        = pairs[pairs['abs_corr'] > THRESHOLD].sort_values('abs_corr', ascending=False)
col_to_short     = dict(zip(Xn.columns, short_names))

if not high_corr.empty:
    print(f"\n{'='*80}")
    print(f"  Feature Pairs with |Correlation| > {THRESHOLD}")
    print(f"{'='*80}")
    for _, row in high_corr.iterrows():
        direction = '+' if row['Correlation'] > 0 else '−'
        a = col_to_short.get(row['Feature A'], row['Feature A'])
        b = col_to_short.get(row['Feature B'], row['Feature B'])
        print(f"  {direction} {row['Correlation']:>6.3f}  |  {a}  vs.  {b}")
    print(f"{'='*80}")
    print(f"  Total: {len(high_corr)} pairs above threshold\n")
else:
    print(f"\n  No feature pairs with |correlation| > {THRESHOLD}\n")
