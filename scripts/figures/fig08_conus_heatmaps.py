# Source: 'Figure 8 and 10 fixes.ipynb', cell 2
# Figure 8 (colorbar fix of LSA cell 266, lines marked # FIX).
# Extracted verbatim; only hardcoded local paths were replaced with configs/paths.yaml lookups.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config import path

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.ticker as ticker
import numpy as np
from pathlib import Path

# =========================
# GLOBAL SETTINGS
# =========================
plt.rcParams.update({
    'font.family':     'sans-serif',
    'font.sans-serif': ['Calibri', 'Arial', 'DejaVu Sans'],
    'font.size':        28,
    'axes.labelsize':   30,
    'axes.titlesize':   30,
    'xtick.labelsize':  28,
    'ytick.labelsize':  28,
    'legend.fontsize':  28,
    'figure.titlesize': 34,
})

# =========================
# CONFIGURATION -- final 10-feature model, NEW C2.04 Type (Oct 2026)
# =========================
# Merged file made by new_type_comparison.py (model class + new C2.04 Type per detection)
MERGED_PATH = path('outputs_dir') / 'new_type_outputs' / 'merged_new_type_predictions.csv.gz'

CONUS_SHP_PATH  = path('conus_shp')
PERMIAN_SHP_PATH    = path('permian_basin_shp')
BAKKEN_SHP_PATH     = path('bakken_shp')
EAGLE_FORD_SHP_PATH = path('eagle_ford_shp')
SAVE_DIR = path('figures_dir')
SAVE_DIR.mkdir(parents=True, exist_ok=True)

YEARS                  = range(2017, 2026)
MIN_DISPLAY_DETECTIONS = 3
VEGETATION_GREEN       = '#228B22'

# ------------------------------------------------------------------
# NOTE ON METHODOLOGY: VIIRS "static" throughout this figure combines
# standard-product Type 2 (other static land source) AND Type 3
# (offshore), consistent with Table 3 and Section 3.4. Offshore
# detections are by definition neither vegetation nor agricultural
# fire; geographic analysis showed Type 3 detections concentrate near
# large inland water bodies (e.g., Lake Michigan) rather than open
# ocean, and the model independently classifies 92.0% of them as
# static heat sources.
# Type values come from the updated VNP14IMGML C2.04 files (Oct 2026).
# ------------------------------------------------------------------
C204_STATIC_TYPES = [2, 3]

CLASS_MAP = {'L': 'vegetation_fire', 'A': 'agriculture_fire', 'S': 'static_heat_source'}

COLOR_PRED = {
    'combined_veg':       VEGETATION_GREEN,
    'vegetation_fire':    VEGETATION_GREEN,
    'agriculture_fire':   '#A0522D',
    'static_heat_source': 'black',
}
COLOR_TYPE = {0: VEGETATION_GREEN, 2: 'black', 3: '#4169E1'}

REGION_STYLE = {
    'permian':    {'edgecolor': '#000000', 'linewidth': 2.5, 'linestyle': '-'},
    'bakken':     {'edgecolor': '#1f77b4', 'linewidth': 2.5, 'linestyle': '-'},
    'eagle_ford': {'edgecolor': '#E74C3C', 'linewidth': 2.5, 'linestyle': '-'},
}
REGION_STYLE_THICK = {
    'permian':    {'edgecolor': '#000000', 'linewidth': 4.0, 'linestyle': '-'},
    'bakken':     {'edgecolor': '#1f77b4', 'linewidth': 4.0, 'linestyle': '-'},
    'eagle_ford': {'edgecolor': '#E74C3C', 'linewidth': 4.0, 'linestyle': '-'},
}

# =========================
# HELPERS
# =========================
def save_fig(fig, filename):
    path = SAVE_DIR / filename
    fig.savefig(path, format='pdf', bbox_inches='tight', facecolor='white', dpi=300)
    fig.savefig(path.with_suffix('.png'), format='png', bbox_inches='tight', facecolor='white', dpi=300)
    print(f"  Saved -> {path}")

def format_lon(x, pos):
    val = abs(x)
    suffix = '°W' if x < 0 else ('°E' if x > 0 else '°')
    return f'{int(round(val))}{suffix}' if abs(val - round(val)) < 0.01 else f'{val:.1f}{suffix}'

def format_lat(x, pos):
    val = abs(x)
    suffix = '°N' if x > 0 else ('°S' if x < 0 else '°')
    return f'{int(round(val))}{suffix}' if abs(val - round(val)) < 0.01 else f'{val:.1f}{suffix}'

def format_map_axes(ax):
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(format_lon))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(format_lat))

def make_sensible_norm(values, min_display=1):
    valid   = values[values >= min_display]
    if len(valid) == 0:
        return mcolors.BoundaryNorm([0,1,5,10], ncolors=256), [0,1,5,10]
    max_val = valid.max()
    if   max_val >= 20000: boundaries = [0, min_display, 10, 100, 1000, 10000, 20000, max_val]
    elif max_val >= 10000: boundaries = [0, min_display, 10, 100, 1000, 10000, max_val]
    elif max_val >   1000: boundaries = [0, min_display, 10, 100, 1000, max_val]
    elif max_val >    100: boundaries = [0, min_display, 10, 50, 100, max_val]
    elif max_val >     10: boundaries = [0, min_display, 5, 10, 25, max_val]
    else:                  boundaries = [0, min_display, max_val]
    boundaries = sorted(set([int(b) for b in boundaries if b >= 0]))
    if len(boundaries) < 2: boundaries = [0, 1]
    return mcolors.BoundaryNorm(boundaries, ncolors=256), boundaries

def format_boundary_labels(boundaries):
    labels = []
    for b in boundaries:
        if   b >= 1000: labels.append(f'{b/1000:.1f}k'.replace('.0k','k'))
        elif b == int(b): labels.append(f'{int(b)}')
        else:             labels.append(f'{b:.1f}')
    return labels

def plot_true_grid_cells(ax, df_subset, col_name, grid_res, cmap, norm,
                          highlight_threshold=None, min_display=1):
    if df_subset.empty or col_name not in df_subset.columns:
        return None, False
    min_lon = np.round(df_subset['lon_bin'].min(), 5)
    max_lon = np.round(df_subset['lon_bin'].max(), 5)
    min_lat = np.round(df_subset['lat_bin'].min(), 5)
    max_lat = np.round(df_subset['lat_bin'].max(), 5)
    cols     = int(np.round((max_lon - min_lon) / grid_res)) + 1
    rows     = int(np.round((max_lat - min_lat) / grid_res)) + 1
    full_lon = np.round(np.linspace(min_lon, max_lon, cols), 5)
    full_lat = np.round(np.linspace(min_lat, max_lat, rows), 5)
    grid     = df_subset.pivot(index='lat_bin', columns='lon_bin', values=col_name)
    grid     = grid.reindex(index=full_lat, columns=full_lon)
    lon_edges = np.append(full_lon - grid_res/2, full_lon[-1] + grid_res/2)
    lat_edges = np.append(full_lat - grid_res/2, full_lat[-1] + grid_res/2)
    X, Y = np.meshgrid(lon_edges, lat_edges)
    Z    = np.ma.masked_invalid(grid.values)
    Z    = np.ma.masked_where(Z < min_display, Z)
    mesh = ax.pcolormesh(X, Y, Z, cmap=cmap, norm=norm, alpha=0.9, edgecolor='none')
    highlight_triggered = False
    if highlight_threshold is not None:
        y_idx, x_idx = np.where(Z >= highlight_threshold)
        if len(y_idx) > 0:
            ax.scatter(full_lon[x_idx], full_lat[y_idx], color='#00FFFF', marker='s',
                       s=80, facecolors='none', edgecolors='#00FFFF', linewidth=2.5, zorder=6)
            highlight_triggered = True
    return mesh, highlight_triggered

def add_region_overlays(ax, regions_dict, thick=False):
    style_dict = REGION_STYLE_THICK if thick else REGION_STYLE
    for key, gdf in regions_dict.items():
        if gdf is not None:
            s = style_dict.get(key, {'edgecolor':'red','linewidth':2.0,'linestyle':'-'})
            gdf.plot(ax=ax, facecolor='none', edgecolor=s['edgecolor'],
                     linewidth=s['linewidth'], linestyle=s['linestyle'], zorder=10)

def _add_scale_bar_corner(ax, corner='lower right', fontsize=14):
    xlim, ylim  = ax.get_xlim(), ax.get_ylim()
    lat_ref     = (ylim[0] + ylim[1]) / 2.0
    km_per_deg  = 111.32 * np.cos(np.radians(lat_ref))
    x_range_km  = (xlim[1] - xlim[0]) * km_per_deg
    y_range     = ylim[1] - ylim[0]
    target      = x_range_km * 0.15
    nice        = [5,10,20,25,50,100,200,250,500,1000,2000]
    length_km   = min(nice, key=lambda x: abs(x - target))
    bar_deg     = length_km / km_per_deg
    xm          = (xlim[1] - xlim[0]) * 0.04
    ym          = y_range * 0.05
    tick_h      = y_range * 0.008
    if 'right' in corner:
        x_end   = xlim[1] - xm
        x_start = x_end - bar_deg
    else:
        x_start = xlim[0] + xm
        x_end   = x_start + bar_deg
    y_pos = ylim[0] + ym
    ax.plot([x_start, x_end], [y_pos, y_pos], color='black', linewidth=2.5, solid_capstyle='butt', zorder=20)
    ax.plot([x_start, x_start], [y_pos-tick_h, y_pos+tick_h], color='black', linewidth=2.0, zorder=20)
    ax.plot([x_end,   x_end],   [y_pos-tick_h, y_pos+tick_h], color='black', linewidth=2.0, zorder=20)
    ax.text((x_start+x_end)/2, y_pos+tick_h+y_range*0.012, f'{length_km} km',
            ha='center', va='bottom', fontsize=fontsize, fontweight='bold', zorder=20,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.85, edgecolor='none'))

# =========================
# DATA LOADING -- merged file (mean_cell model class + NEW C2.04 Type)
# =========================
def load_all_years():
    df = pd.read_csv(MERGED_PATH, usecols=['lat', 'lon', 'date', 'year', 'pred3', 'type_new'])
    df = df[df['year'].isin(YEARS)].copy()
    df['date'] = pd.to_datetime(df['date'])
    df['Type'] = df['type_new'].astype(int)
    df['pred_class'] = df['pred3'].map(CLASS_MAP)
    df = df.drop(columns=['type_new', 'pred3'])
    print(f"Loaded {len(df):,} records from merged file (new C2.04 Type)")
    return df

# =========================
# FIG 8 — HEATMAP 2x2 (Panels A-D), static = Type 2 + Type 3 (offshore)
# =========================
def plot_combined_comparison_maps_2x2(df, bounds_gdf=None, region_overlays=None,
                                        grid_res=0.1, region_name="CONUS",
                                        highlight_threshold=None):
    if df.empty: return
    if region_overlays is None: region_overlays = {}
    df = df.copy()
    is_regional = region_name != "CONUS"

    df['lat_bin'] = (np.floor(df['lat'] / grid_res) * grid_res).round(5)
    df['lon_bin'] = (np.floor(df['lon'] / grid_res) * grid_res).round(5)
    df['c204_static_combined'] = df['Type'].isin(C204_STATIC_TYPES)

    pred_counts = df.groupby(['lat_bin','lon_bin','pred_class']).size().unstack(fill_value=0).reset_index()
    for col in ['vegetation_fire','agriculture_fire','static_heat_source']:
        if col not in pred_counts.columns: pred_counts[col] = 0
    pred_counts['combined_veg'] = pred_counts['vegetation_fire'] + pred_counts['agriculture_fire']

    # C2.04 vegetation (Type 0) and static (Type 2 + Type 3, combined) counts per cell
    veg_counts = df[df['Type'] == 0].groupby(['lat_bin', 'lon_bin']).size().reset_index(name='c204_veg')
    static_counts = df[df['c204_static_combined']].groupby(['lat_bin', 'lon_bin']).size().reset_index(name='c204_static')

    merged = pred_counts.merge(veg_counts, on=['lat_bin', 'lon_bin'], how='outer')
    merged = merged.merge(static_counts, on=['lat_bin', 'lon_bin'], how='outer')
    merged[['c204_veg', 'c204_static']] = merged[['c204_veg', 'c204_static']].fillna(0)
    merged = merged.fillna(0)

    panels_info = [
        (0, 0, 'c204_static',        'a) VIIRS Standard product \u2014 Static (incl. offshore)'),
        (0, 1, 'static_heat_source', 'b) Model \u2014 Static'),
        (1, 0, 'c204_veg',           'c) VIIRS Standard product \u2014 Vegetation'),
        (1, 1, 'combined_veg',       'd) Model \u2014 Vegetation'),
    ]

    all_counts = [merged[col].values[merged[col].values > 0]
                  for _, _, col, _ in panels_info if col in merged.columns]
    if all_counts:
        combined_vals = np.concatenate(all_counts)
        norm_use, bounds_use = make_sensible_norm(combined_vals, min_display=MIN_DISPLAY_DETECTIONS)
    else:
        bounds_use = [0,1,5,10,50]
        norm_use   = mcolors.BoundaryNorm(bounds_use, ncolors=256)
    print("Colorbar boundaries (for caption):", bounds_use)

    lon_pad = grid_res * 2
    lat_pad = grid_res * 2
    if bounds_gdf is not None:
        b = bounds_gdf.total_bounds
        x_min, y_min, x_max, y_max = b[0]-lon_pad, b[1]-lat_pad, b[2]+lon_pad, b[3]+lat_pad
    else:
        x_min = merged['lon_bin'].min() - lon_pad
        x_max = merged['lon_bin'].max() + lon_pad
        y_min = merged['lat_bin'].min() - lat_pad
        y_max = merged['lat_bin'].max() + lat_pad

    fig = plt.figure(figsize=(26, 15))
    gs  = fig.add_gridspec(2, 2, hspace=0.04, wspace=0.04)
    gs.update(left=0.07, right=0.96, top=0.95, bottom=0.12)

    sc       = None
    ax_base  = None
    any_hl   = False
    bottom_left_ax = None

    for (r, c, col_name, panel_title) in panels_info:
        ax = fig.add_subplot(gs[r, c]) if ax_base is None else \
             fig.add_subplot(gs[r, c], sharex=ax_base, sharey=ax_base)
        if ax_base is None: ax_base = ax
        if r == 1 and c == 0: bottom_left_ax = ax

        ax.set_axisbelow(True)
        ax.grid(True, color='gray', linestyle=':', linewidth=0.5, alpha=0.3)

        if bounds_gdf is not None:
            bounds_gdf.plot(ax=ax, facecolor='none', edgecolor='black',
                             linewidth=3.5 if is_regional else 0.5,
                             alpha=0.8 if is_regional else 0.5)

        if r == 0:
            add_region_overlays(ax, region_overlays, thick=is_regional)

        if col_name in merged.columns:
            mesh, triggered = plot_true_grid_cells(
                ax, merged, col_name, grid_res, 'YlOrRd', norm_use,
                highlight_threshold, min_display=MIN_DISPLAY_DETECTIONS)
            if mesh:      sc  = mesh
            if triggered: any_hl = True

        ax.set_aspect('equal')
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        format_map_axes(ax)

        if r < 1: ax.tick_params(labelbottom=False)
        if c > 0: ax.tick_params(labelleft=False)

        ax.set_title(panel_title, loc='left', fontweight='bold', pad=10, fontsize=30)

    if bottom_left_ax is not None:
        _add_scale_bar_corner(bottom_left_ax, corner='lower left', fontsize=16)

    if sc:
        cbar_ax = fig.add_axes([0.18, 0.04, 0.64, 0.02])
        # FIX (Fig 8): cells with < MIN_DISPLAY_DETECTIONS are masked and never drawn, so the
        # 0-3 segment is dropped from the colorbar. The colorbar is built from the map's own
        # segment colors, so every color matches the maps exactly; the maps are unchanged.
        shown_bounds = [b for b in bounds_use if b >= MIN_DISPLAY_DETECTIONS]
        seg_colors = [sc.cmap(sc.norm((lo + hi) / 2)) for lo, hi in zip(shown_bounds[:-1], shown_bounds[1:])]
        cb_cmap = mcolors.ListedColormap(seg_colors)
        cb_sm   = plt.cm.ScalarMappable(cmap=cb_cmap, norm=mcolors.BoundaryNorm(shown_bounds, cb_cmap.N))
        cb_sm.set_array([])
        cbar    = fig.colorbar(cb_sm, cax=cbar_ax, orientation='horizontal', alpha=0.9)
        cbar.set_ticks(shown_bounds)
        cbar.set_label('Total detections', fontsize=26, labelpad=10)
        cbar.ax.tick_params(labelsize=26)
        cbar.ax.set_xticklabels(format_boundary_labels(shown_bounds))
        print("Colorbar shown (after fix):", shown_bounds)

    legend_handles = []
    if any_hl and highlight_threshold is not None:
        legend_handles.append(mlines.Line2D([], [], color='#00FFFF', marker='s',
            linestyle='None', markersize=12, markeredgewidth=3, markerfacecolor='none',
            label=f'>= {highlight_threshold:,} Detections'))
    if region_overlays and not is_regional:
        for key, label in [('permian','Permian Basin'),('bakken','Bakken Formation'),
                            ('eagle_ford','Eagle Ford Shale')]:
            if region_overlays.get(key) is not None:
                legend_handles.append(mlines.Line2D([0],[0],
                    color=REGION_STYLE[key]['edgecolor'], linewidth=3, label=label))
    if legend_handles:
        top_left_ax = fig.axes[0]
        top_left_ax.legend(handles=legend_handles, loc='lower left',
                           fontsize=18, frameon=True, framealpha=0.9,
                           edgecolor='#aaaaaa', fancybox=False)

    safe   = region_name.replace(' ','_').lower()
    hl_tag = f'_hl{highlight_threshold}' if highlight_threshold else ''
    save_fig(fig, f'heatmap_2x2_{safe}{hl_tag}_v2.pdf')   # FIX: _v2 so the original is kept
    plt.show()

# =========================
# EXECUTION
# =========================
print("Loading data...")
df_all = load_all_years()

conus_gdf      = gpd.read_file(CONUS_SHP_PATH).to_crs("EPSG:4326") if CONUS_SHP_PATH.exists() else None
permian_gdf    = gpd.read_file(PERMIAN_SHP_PATH).to_crs("EPSG:4326")    if PERMIAN_SHP_PATH.exists()    else None
bakken_raw     = gpd.read_file(BAKKEN_SHP_PATH).to_crs("EPSG:4326")     if BAKKEN_SHP_PATH.exists()     else None
bakken_gdf     = bakken_raw.iloc[[1]].copy()                              if bakken_raw is not None       else None
eagle_ford_gdf = gpd.read_file(EAGLE_FORD_SHP_PATH).to_crs("EPSG:4326") if EAGLE_FORD_SHP_PATH.exists() else None

region_overlays = {k: v for k, v in
    [('permian', permian_gdf), ('bakken', bakken_gdf), ('eagle_ford', eagle_ford_gdf)]
    if v is not None}

if not df_all.empty:
    print("\nFig 8: CONUS Heatmap 2x2 (Panels A-D, static = Type 2 + Type 3 offshore)"); print("="*70)
    plot_combined_comparison_maps_2x2(df_all, bounds_gdf=conus_gdf,
        region_overlays=region_overlays, grid_res=0.1, region_name="CONUS")
    print(f"\nAll figures saved to: {SAVE_DIR}")
else:
    print("No data loaded -- check MERGED_PATH.")
