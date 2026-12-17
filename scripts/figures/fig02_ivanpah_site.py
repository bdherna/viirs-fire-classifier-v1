# Source: 'LSA graphs and stuff (1).ipynb', cell 270
# Figure 2. Reads the merged predictions file from scripts/10_viirs_type_comparison.py.
# Extracted verbatim; only hardcoded local paths were replaced with configs/paths.yaml lookups.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config import path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.colors as mcolors
from matplotlib.ticker import FuncFormatter
import numpy as np
import contextily as cx
from matplotlib.lines import Line2D
from pathlib import Path

# =========================
# SETTINGS -- NEW C2.04 Type via merged file
# =========================
MERGED_PATH = path('outputs_dir') / 'new_type_outputs' / 'merged_new_type_predictions.csv.gz'
SAVE_DIR = path('figures_dir')
SAVE_DIR.mkdir(parents=True, exist_ok=True)

YEARS = range(2017, 2026)

FOCUS_LAT, FOCUS_LON = 35.55462, -115.46921
WINDOW = 0.025
GRID_STEP = 0.01

X_PAD_FACTOR = 1.2
Y_PAD_FACTOR = 1.2

# Explicit Font Size Scalers
PANEL_LABEL_FS = 28  # Panel title labels
LEGEND_FS      = 22  # Bottom legend text
MARKER_SIZE    = 16  # Legend marker size
TICK_FS        = 14  # Degree tick labels (kept smaller so it doesn't crowd map)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Calibri', 'Arial', 'DejaVu Sans'],
    'axes.titlesize': PANEL_LABEL_FS,
})

CELL_LAT = np.floor(FOCUS_LAT / GRID_STEP) * GRID_STEP
CELL_LON = np.floor(FOCUS_LON / GRID_STEP) * GRID_STEP

# 0=Veg/Ag, 1=Volcano, 2=Static, 3=Offshore
CLASS_COLORS = ['#228B22', 'orange', 'black', 'blue']
class_cmap = mcolors.ListedColormap(CLASS_COLORS)
class_norm = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4)

min_lon = np.floor((CELL_LON - WINDOW) / GRID_STEP) * GRID_STEP
max_lon = np.ceil((CELL_LON + WINDOW * X_PAD_FACTOR) / GRID_STEP) * GRID_STEP
mesh_lons = np.arange(min_lon, max_lon + (GRID_STEP / 2), GRID_STEP)

min_lat = np.floor((CELL_LAT - WINDOW) / GRID_STEP) * GRID_STEP
max_lat = np.ceil((CELL_LAT + WINDOW * Y_PAD_FACTOR) / GRID_STEP) * GRID_STEP
mesh_lats = np.arange(min_lat, max_lat + (GRID_STEP / 2), GRID_STEP)

# =========================
# LOAD DATA (ALL YEARS, merged file: model class + NEW C2.04 Type)
# =========================
print("Loading merged detections...")
df = pd.read_csv(MERGED_PATH, usecols=['lat', 'lon', 'year', 'pred3', 'type_new'])
df = df[
    df['year'].isin(list(YEARS)) &
    df['lat'].between(CELL_LAT - WINDOW, CELL_LAT + WINDOW * Y_PAD_FACTOR) &
    df['lon'].between(CELL_LON - WINDOW, CELL_LON + WINDOW * X_PAD_FACTOR)
].copy()

# VIIRS Type is already numeric (0/1/2/3); model: landscape + agri = 0, static = 2
df['Type'] = df['type_new'].fillna(-1).astype(int)
df['pred_class'] = df['pred3'].map({'L': 0, 'A': 0, 'S': 2}).fillna(-1).astype(int)

for year, n in df.groupby('year').size().items():
    print(f"  {year}: Found {n} detections in window.")
print(f"Total detections mapped across all years: {len(df):,}")

# Counts for the caption (whole window and target cell)
in_cell = (df['lat'].between(CELL_LAT, CELL_LAT + GRID_STEP) &
           df['lon'].between(CELL_LON, CELL_LON + GRID_STEP))
for label, sub in [("Window", df), ("Target cell", df[in_cell])]:
    n = len(sub)
    if n == 0:
        print(f"\n{label}: no detections")
        continue
    print(f"\n{label} (n={n:,})")
    print(f"  VIIRS Type 0 (veg):    {(sub['Type'] == 0).sum():,} ({(sub['Type'] == 0).mean()*100:.1f}%)")
    print(f"  VIIRS Type 2 (static): {(sub['Type'] == 2).sum():,} ({(sub['Type'] == 2).mean()*100:.1f}%)")
    print(f"  VIIRS Type 3 (offsh.): {(sub['Type'] == 3).sum():,} ({(sub['Type'] == 3).mean()*100:.1f}%)")
    print(f"  Model static:          {(sub['pred3'] == 'S').sum():,} ({(sub['pred3'] == 'S').mean()*100:.1f}%)")
    print(f"  Model landscape:       {(sub['pred3'] == 'L').sum():,} ({(sub['pred3'] == 'L').mean()*100:.1f}%)")
    print(f"  Model agri:            {(sub['pred3'] == 'A').sum():,} ({(sub['pred3'] == 'A').mean()*100:.1f}%)")

# =========================
# LEGEND SETUP
# =========================
LEGEND_PATCHES = [
    patches.Patch(facecolor='skyblue', edgecolor='blue', alpha=0.35,
                  linewidth=2.5, label='Focal cell'),
    patches.Patch(facecolor='orange', edgecolor='darkorange', alpha=0.15,
                  linewidth=1.5, label='Neighboring cells')
]

LEGEND_CLASS = [
    Line2D([0], [0], marker='o', color='w', label='Vegetation fire',
           markerfacecolor=CLASS_COLORS[0], markeredgecolor='black', markersize=MARKER_SIZE),
    Line2D([0], [0], marker='o', color='w', label='Static heat source',
           markerfacecolor=CLASS_COLORS[2], markeredgecolor='black', markersize=MARKER_SIZE),
] + LEGEND_PATCHES

# =========================
# PANEL RENDERER
# =========================
def render_panel(ax, data_mode='VIIRS', with_satellite=True):
    # Target cell
    ax.add_patch(patches.Rectangle(
        (CELL_LON, CELL_LAT), GRID_STEP, GRID_STEP,
        linewidth=2.5, edgecolor='blue', facecolor='skyblue',
        alpha=0.35, zorder=2))

    # Neighbors
    for i in [-1, 0, 1]:
        for j in [-1, 0, 1]:
            if i == 0 and j == 0:
                continue
            ax.add_patch(patches.Rectangle(
                (CELL_LON + i * GRID_STEP, CELL_LAT + j * GRID_STEP),
                GRID_STEP, GRID_STEP,
                linewidth=1.5, edgecolor='darkorange', facecolor='orange',
                alpha=0.15, zorder=2))

    # Grid lines
    for l in mesh_lons:
        ax.axvline(l, color='blue', linewidth=1.0, alpha=0.45, zorder=3)
    for l in mesh_lats:
        ax.axhline(l, color='blue', linewidth=1.0, alpha=0.45, zorder=3)

    # Detections
    target_col = 'Type' if data_mode == 'VIIRS' else 'pred_class'
    ax.scatter(df['lon'], df['lat'], c=df[target_col],
               cmap=class_cmap, norm=class_norm,
               s=55, alpha=0.55, edgecolor='black', linewidths=1.0, zorder=4)

    ax.set_xlim(CELL_LON - WINDOW, CELL_LON + WINDOW * X_PAD_FACTOR)
    ax.set_ylim(CELL_LAT - WINDOW, CELL_LAT + WINDOW * Y_PAD_FACTOR)
    ax.set_aspect(1 / np.cos(np.radians(FOCUS_LAT)))

    # Degree-formatted ticks at every other grid line, no axis labels
    ax.set_xticks(mesh_lons[1::2])
    ax.set_yticks(mesh_lats[1::2])
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f'{abs(v):.1f}°W' if v < 0 else f'{v:.1f}°E'
    ))
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f'{v:.1f}°N' if v >= 0 else f'{abs(v):.1f}°S'
    ))
    ax.tick_params(axis='both', which='major',
                   labelsize=TICK_FS, length=4, direction='out',
                   pad=2, colors='black')
    ax.set_xlabel('')
    ax.set_ylabel('')

    if with_satellite:
        cx.add_basemap(ax, crs="EPSG:4326",
                       source=cx.providers.Esri.WorldImagery,
                       zorder=1, attribution=False)

    ax.grid(False)

# =========================
# FIGURE: SIDE-BY-SIDE COMPARISON
# =========================
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(26, 12))

render_panel(ax_a, data_mode='VIIRS')
ax_a.set_title('a) VIIRS Standard product',
               loc='left', fontweight='bold', pad=12, fontsize=PANEL_LABEL_FS)

render_panel(ax_b, data_mode='Model')
ax_b.set_title('b) ML model',
               loc='left', fontweight='bold', pad=12, fontsize=PANEL_LABEL_FS)

# 4-column legend pinned at the bottom
fig.legend(handles=LEGEND_CLASS, loc='lower center', ncol=4, fontsize=LEGEND_FS,
           framealpha=0.9, edgecolor='gray', bbox_to_anchor=(0.5, 0.01))

# Pull panels closer together; keep room for bottom legend
plt.subplots_adjust(wspace=-0.38, bottom=0.15)

save_path = SAVE_DIR / 'ivanpah_viirs_vs_model_multiyear.pdf'
fig.savefig(save_path, format='pdf', bbox_inches='tight', facecolor='white', dpi=300)
fig.savefig(save_path.with_suffix('.png'), format='png', bbox_inches='tight', facecolor='white', dpi=300)
print(f"Saved -> {save_path}")

plt.show()
