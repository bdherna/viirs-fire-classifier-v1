# Source: 'LSA graphs and stuff (1).ipynb', cell 267
# Figure 13. Reads the merged predictions file and the 0.005-degree static mask.
# Changes from the notebook: local paths moved to configs/paths.yaml; some comments and console messages reworded (no logic changes).
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config import path

# ============================================================
# SITE COMPARISON FIGURE — 3 rows × 2 cols (PORTRAIT)
# NEW C2.04 Type (Oct 2026), via merged file
# ============================================================
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import FuncFormatter, MultipleLocator
from matplotlib.lines import Line2D
import contextily as cx
import numpy as np
from pathlib import Path
from shapely.geometry import Polygon, MultiPolygon

plt.rcParams.update({
    'font.family':     'sans-serif',
    'font.sans-serif': ['Calibri', 'Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size':        22,
    'axes.titlesize':   28,
    'axes.labelsize':   24,
    'xtick.labelsize':  18,
    'ytick.labelsize':  18,
    'legend.fontsize':  22,
    'pdf.fonttype':     42,
    'ps.fonttype':      42,
})

MASK_LW         = 2.0
MASK_COLOR      = 'black'
MASK_FILL_ALPHA = 0.6
PANEL_TAG_FS    = 32
ROW_LABEL_FS    = 22
COL_TITLE_FS    = 30
LEGEND_FS       = 20
MARKER_ALPHA    = 0.55
MARKER_SIZE     = 70
SCALE_BAR_KM    = 2

MERGED_PATH = path('outputs_dir') / 'new_type_outputs' / 'merged_new_type_predictions.csv.gz'
YEARS       = range(2017, 2026)
CLASS_MAP   = {'L': 'vegetation_fire', 'A': 'agriculture_fire', 'S': 'static_heat_source'}

STATIC_MASK_SHP = path('ml_data_dir') / 'models' / '10_features_grouped_stratified_FINAL' / 'static_masks' / 'static_mask_CONUS_2017_2025_0yr_10mo_buf0.005.shp'

SAVE_DIR = path('figures_dir')
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# tick spacing per site (degrees) — manually set for clean labels
SITES = {
    "Port of Indiana":       {"lat":  41.62186,   "lon":  -87.37053,   "window": 0.070, "tick": 0.05, "lat_offset": 0.017, "lon_offset": -0.035},
    "Permian Basin Flare":   {"lat":  31.6270963, "lon": -104.0174485, "window": 0.040, "tick": 0.02, "lat_offset": 0.01,   "lon_offset": -0.02},
    "Landfill (Irvine, CA)": {"lat":  33.71420,   "lon": -117.70339,   "window": 0.040, "tick": 0.02, "lat_offset": 0.0,   "lon_offset": 0.0},
}

CLASS_COLORS = {
    0:  '#2ecc71',
    2:  '#1a1a1a',
    3:  '#3498db',
    'vegetation_fire':    '#2ecc71',
    'static_heat_source': '#1a1a1a',
    'agriculture_fire':   '#8B4513',
}

# -- Load Static Mask ---------------------------------------------------------
print("Loading mask...")
static_mask_gdf = gpd.read_file(STATIC_MASK_SHP)
if static_mask_gdf.crs is None:
    static_mask_gdf.set_crs(epsg=4326, inplace=True)
elif static_mask_gdf.crs.to_epsg() != 4326:
    static_mask_gdf = static_mask_gdf.to_crs(epsg=4326)
print(f"  {len(static_mask_gdf):,} features\n")

# -- Load Detections (merged file: model class + NEW C2.04 Type) ---------------
# Bounding box across all 3 site windows to filter fast
min_lat = min(s['lat'] + s.get('lat_offset', 0) - s['window']*1.5 for s in SITES.values())
max_lat = max(s['lat'] + s.get('lat_offset', 0) + s['window']*1.5 for s in SITES.values())
min_lon = min(s['lon'] + s.get('lon_offset', 0) - s['window']*1.5 for s in SITES.values())
max_lon = max(s['lon'] + s.get('lon_offset', 0) + s['window']*1.5 for s in SITES.values())

print("Loading merged detections...")
df_all = pd.read_csv(MERGED_PATH, usecols=['lat', 'lon', 'year', 'pred3', 'type_new'])
df_all = df_all[
    df_all['year'].isin(YEARS) &
    df_all['lat'].between(min_lat, max_lat) &
    df_all['lon'].between(min_lon, max_lon)
].copy()
df_all['Type'] = df_all['type_new'].fillna(-1).astype(int)
df_all['pred_class'] = df_all['pred3'].map(CLASS_MAP)
df_all = df_all.drop(columns=['type_new', 'pred3'])
print(f"Total points loaded in site windows: {len(df_all):,}\n")


# Formatters that drop unnecessary trailing zeros to reduce sig figs
def _fmt_lon(v, _):
    val_str = f'{abs(v):.2f}'.rstrip('0').rstrip('.')
    return f'{val_str}°W' if v < 0 else f'{val_str}°E'


def _fmt_lat(v, _):
    val_str = f'{abs(v):.2f}'.rstrip('0').rstrip('.')
    return f'{val_str}°N' if v >= 0 else f'{val_str}°S'


def add_scale_bar_km(ax, length_km=2, fontsize=15, loc='bottom_right'):
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    lat_ref    = (ylim[0] + ylim[1]) / 2.0
    km_per_deg = 111.32 * np.cos(np.radians(lat_ref))
    bar_deg    = length_km / km_per_deg
    xm         = (xlim[1] - xlim[0]) * 0.05
    ym         = (ylim[1] - ylim[0]) * 0.06
    tick_h     = (ylim[1] - ylim[0]) * 0.012

    if loc == 'bottom_right':
        x_end      = xlim[1] - xm
        x_start    = x_end - bar_deg
        y_pos      = ylim[0] + ym
        text_y     = y_pos + tick_h + (ylim[1]-ylim[0])*0.015
        va_align   = 'bottom'
    elif loc == 'top_left':
        x_start    = xlim[0] + xm
        x_end      = x_start + bar_deg
        y_pos      = ylim[1] - ym
        text_y     = y_pos - tick_h - (ylim[1]-ylim[0])*0.015
        va_align   = 'top'

    ax.plot([x_start, x_end], [y_pos, y_pos],
            color='white', linewidth=3.0, solid_capstyle='butt', zorder=10)
    for x in [x_start, x_end]:
        ax.plot([x, x], [y_pos-tick_h, y_pos+tick_h],
                color='white', linewidth=2.0, zorder=10)
    ax.text((x_start+x_end)/2, text_y,
            f'{length_km} km', ha='center', va=va_align,
            fontsize=fontsize, fontweight='bold', color='white', zorder=10)


def inspect_detections(subset, site_name):
    """Print the site breakdown and return the stats used for the caption."""
    n = len(subset)
    def p(mask):
        return (mask.sum() / n * 100) if n > 0 else 0.0

    stats = dict(
        n=n,
        veg=p(subset['Type'] == 0),
        t2=p(subset['Type'] == 2),
        t3=p(subset['Type'] == 3),
        static_all=p(subset['Type'].isin([2, 3])),
        m_land=p(subset['pred_class'] == 'vegetation_fire'),
        m_ag=p(subset['pred_class'] == 'agriculture_fire'),
        m_static=p(subset['pred_class'] == 'static_heat_source'),
    )

    print(f"  {'-'*52}")
    print(f"  {site_name}  (n={n:,})")
    print(f"  VIIRS Standard Product (new Type):")
    for t, label in [(0, 'Vegetation fire (Type 0)'),
                     (2, 'Static heat source (Type 2)'),
                     (3, 'Offshore (Type 3)')]:
        c = (subset['Type'] == t).sum()
        print(f"    {label:<38} {c:>6,}  ({(c/n*100) if n else 0:.1f}%)")
    print(f"  Model Estimate:")
    for cls, label in [('vegetation_fire', 'Landscape fire'),
                       ('static_heat_source', 'Static heat source'),
                       ('agriculture_fire', 'Agriculture fire')]:
        c = (subset['pred_class'] == cls).sum()
        print(f"    {label:<38} {c:>6,}  ({(c/n*100) if n else 0:.1f}%)")
    print()
    return stats


def render_panel(ax, subset, data_mode, center_lat, center_lon, window_lat, window_lon, lat_aspect, tick_step, site_name):
    buf_lat = window_lat * 0.8
    buf_lon = window_lon * 0.8
    ax.set_xlim(center_lon-window_lon-buf_lon, center_lon+window_lon+buf_lon)
    ax.set_ylim(center_lat-window_lat-buf_lat, center_lat+window_lat+buf_lat)
    cx.add_basemap(ax, crs="EPSG:4326",
                   source=cx.providers.Esri.WorldImagery,
                   zoom='auto', zorder=1, attribution=False,
                   reset_extent=False)
    ax.set_xlim(center_lon-window_lon, center_lon+window_lon)
    ax.set_ylim(center_lat-window_lat, center_lat+window_lat)

    ax.set_aspect(lat_aspect, adjustable='box')

    local_mask = static_mask_gdf.cx[
        center_lon-window_lon: center_lon+window_lon,
        center_lat-window_lat: center_lat+window_lat,
    ]
    if not local_mask.empty:
        dissolved = local_mask.geometry.buffer(1e-5).unary_union.buffer(-1e-5)
        geoms = dissolved.geoms if isinstance(dissolved, MultiPolygon) else [dissolved]
        for geom in geoms:
            if isinstance(geom, Polygon):
                x, y = geom.exterior.xy
                ax.fill(x, y, facecolor='white', edgecolor='none', alpha=MASK_FILL_ALPHA, zorder=3)
                ax.plot(x, y, color=MASK_COLOR, linewidth=MASK_LW, zorder=4)

    # Detections
    if data_mode == 'VIIRS':
        for type_val, color, z_ord in [(0, CLASS_COLORS[0], 5),
                                       (3, CLASS_COLORS[3], 5),
                                       (2, CLASS_COLORS[2], 6)]:
            pts = subset[subset['Type'] == type_val]
            if len(pts):
                ax.scatter(pts['lon'], pts['lat'], c=color,
                           s=MARKER_SIZE, alpha=MARKER_ALPHA,
                           edgecolor='none', zorder=z_ord)
    else:
        for cls, color, z_ord in [('vegetation_fire',    CLASS_COLORS['vegetation_fire'], 5),
                                  ('agriculture_fire',   CLASS_COLORS['agriculture_fire'], 5),
                                  ('static_heat_source', CLASS_COLORS['static_heat_source'], 6)]:
            pts = subset[subset['pred_class'] == cls]
            if len(pts):
                ax.scatter(pts['lon'], pts['lat'], c=color,
                           s=MARKER_SIZE, alpha=MARKER_ALPHA,
                           edgecolor='none', zorder=z_ord)

    ax.xaxis.set_major_locator(MultipleLocator(tick_step))
    ax.yaxis.set_major_locator(MultipleLocator(tick_step))
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_lon))
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_lat))
    ax.tick_params(axis='both', labelsize=18, length=4,
                   direction='out', pad=6, colors='black')
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.grid(False)

    # Scale bar at top left for Permian Basin, bottom right otherwise
    scale_loc = 'top_left' if 'Permian Basin' in site_name else 'bottom_right'
    add_scale_bar_km(ax, length_km=SCALE_BAR_KM, fontsize=15, loc=scale_loc)


# ==============================================================================
# BUILD FIGURE
# ==============================================================================
n_sites      = len(SITES)
panel_labels = [[f'({chr(97+r*2)})', f'({chr(97+r*2+1)})'] for r in range(n_sites)]
col_titles   = ['VIIRS Standard product', 'Model estimate']

fig, axes = plt.subplots(n_sites, 2,
                         figsize=(18, 8.5*n_sites),
                         gridspec_kw={'hspace': 0.12, 'wspace': 0.06})

print("="*56)
print("DETECTION INSPECTION BY SITE")
print("="*56)

site_stats = {}

for row_idx, (site_name, site_info) in enumerate(SITES.items()):
    lat        = site_info['lat']
    lon        = site_info['lon']
    window     = site_info['window']
    tick_step  = site_info['tick']
    lat_offset = site_info.get('lat_offset', 0.0)
    lon_offset = site_info.get('lon_offset', 0.0)

    lat_aspect = 1.0 / np.cos(np.radians(lat))
    window_lat = window
    window_lon = window * lat_aspect

    render_lat = lat + lat_offset
    render_lon = lon + lon_offset

    subset = df_all[
        (df_all['lat'].between(render_lat-window_lat, render_lat+window_lat)) &
        (df_all['lon'].between(render_lon-window_lon, render_lon+window_lon))
    ].copy()

    site_stats[site_name] = inspect_detections(subset, site_name)

    for ci, data_mode in enumerate(['VIIRS', 'Model']):
        ax = axes[row_idx, ci]
        render_panel(ax, subset, data_mode, render_lat, render_lon, window_lat, window_lon, lat_aspect, tick_step, site_name)

        ax.text(0.03, 0.03, panel_labels[row_idx][ci],
                transform=ax.transAxes, fontsize=PANEL_TAG_FS,
                fontweight='bold', va='bottom', ha='left', color='black',
                zorder=20,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.9, boxstyle='round,pad=0.2'))

        if row_idx == 0:
            ax.set_title(col_titles[ci], fontsize=COL_TITLE_FS,
                         fontweight='bold', pad=14)

        if ci == 0:
            ax.set_ylabel(f'{site_name}\nn = {len(subset):,}',
                          fontsize=ROW_LABEL_FS, fontweight='bold', labelpad=10)
        else:
            ax.tick_params(labelleft=False)

# -- Legend -------------------------------------------------------------------
legend_handles = [
    mpatches.Patch(color=CLASS_COLORS[0],                  label='Landscape fires'),
    mpatches.Patch(color=CLASS_COLORS['agriculture_fire'], label='Agricultural fires'),
    mpatches.Patch(color=CLASS_COLORS[2],                  label='Static heat sources'),
    mpatches.Patch(color=CLASS_COLORS[3],                  label='Offshore (VIIRS)'),
    Line2D([0], [0], color=MASK_COLOR, linewidth=2.5,      label='Static mask'),
]

axes[0, 1].legend(
    handles=legend_handles,
    loc='upper right',
    fontsize=LEGEND_FS,
    framealpha=0.85,
    edgecolor='gray',
    ncol=1,
)

plt.subplots_adjust(wspace=0.06, hspace=0.12,
                    top=0.95, bottom=0.03,
                    left=0.12, right=0.98)

# -- Caption (numbers filled from the new-Type site stats) --------------------
pi = site_stats["Port of Indiana"]
pb = site_stats["Permian Basin Flare"]
ir = site_stats["Landfill (Irvine, CA)"]

CAPTION = (
    "Figure X. Site-level comparison of VIIRS C2.04 standard product classifications (left column) "
    "and RF model estimates (right column) for three representative thermal anomaly sources: "
    "Port of Indiana steel mill (a–b), Permian Basin gas flare cluster (c–d), and Irvine, CA landfill (e–f). "
    "Points represent individual VIIRS 375 m active fire detections aggregated across 2017–2025. "
    f"At the Port of Indiana (n={pi['n']:,}), the standard product classified {pi['t3']:.1f}% of detections as offshore, "
    f"{pi['veg']:.1f}% as vegetation fires, and {pi['t2']:.1f}% as static land sources, "
    f"whereas the model classified {pi['m_static']:.1f}% as static heat sources. "
    f"At the Permian Basin flare (n={pb['n']:,}), the standard product classified {pb['veg']:.1f}% as vegetation fires "
    f"and {pb['static_all']:.1f}% as static sources, compared with {pb['m_static']:.1f}% static heat sources in the model. "
    f"At the Irvine landfill (n={ir['n']:,}), the model identified {ir['m_static']:.1f}% of detections "
    f"as static heat sources, compared with {ir['static_all']:.1f}% in the standard product "
    f"(which labeled {ir['veg']:.1f}% as vegetation fires). "
    "The 2×2 km cumulative static mask is shown as a black outline with white fill (alpha=0.6) "
    "over the satellite basemap. Basemap: Esri World Imagery."
)

# -- Save ---------------------------------------------------------------------
save_pdf = SAVE_DIR / 'fig_site_comparisons.pdf'
save_png = SAVE_DIR / 'fig_site_comparisons.png'
fig.savefig(save_pdf, format='pdf', bbox_inches='tight', facecolor='white', dpi=300)
fig.savefig(save_png, format='png', bbox_inches='tight', facecolor='white', dpi=300)
print(f"Saved -> {save_pdf}")
print(f"Saved -> {save_png}")
print(f"\n--- CAPTION ---\n{CAPTION}")
plt.show()
