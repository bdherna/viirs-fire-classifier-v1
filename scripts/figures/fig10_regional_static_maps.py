# Source: 'Figure 8 and 10 fixes.ipynb', cell 4
# Figure 10 (colorbar-label fix of LSA cell 268, lines marked # FIX).
# Changes from the notebook: local paths moved to configs/paths.yaml; some comments and console messages reworded (no logic changes).
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config import path

import pandas as pd
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.lines as mlines
import calendar
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from pathlib import Path

# ============================================================
# CONFIGURATION (Mac) -- NEW C2.04 Type via merged file
# ============================================================
MERGED_PATH = path('outputs_dir') / 'new_type_outputs' / 'merged_new_type_predictions.csv.gz'
SAVE_DIR    = path('figures_dir')
SAVE_DIR.mkdir(parents=True, exist_ok=True)

YEARS_FULL     = range(2017, 2026)   # CONUS time series + regional annual lines
YEARS_REGIONAL = range(2018, 2026)   # Regional gridded static maps (matches Table 3's window)
GRID_RES       = 0.03

REGIONS_ORDERED = [
    ("Bakken Formation", path('bakken_shp')),
    ("Permian Basin",    path('permian_basin_shp')),
    ("Eagle Ford Shale", path('eagle_ford_shp')),
]

CLASS_MAP = {'L': 'vegetation_fire', 'A': 'agriculture_fire', 'S': 'static_heat_source'}

# ------------------------------------------------------------
# VIIRS "static" in these figures combines standard-product Type 2
# (other static land source) and Type 3 (offshore). Offshore detections
# are not landscape or agricultural fire, so they are grouped with static
# sources for the vegetation-vs-static comparison. Type values come from
# the updated VNP14IMGML C2.04 files (Oct 2026).
# ------------------------------------------------------------
C204_STATIC_TYPES = [2, 3]  # static land source + offshore

colors_bp = ['#FFFFFF', '#9B59B6', '#4A235A', '#000000']
cmap_bp = LinearSegmentedColormap.from_list('white_purple_black', colors_bp, N=256)
cmap_bp.set_bad(color='white')

CAPTION_CONUS_TS = (
    "Figure X. CONUS-wide VIIRS detections (2017-2025). "
    "Top row: Annual total detections. Bottom row: Average monthly detections. "
    "Left column: C2.04 standard product (Type 0 = Vegetation; Static = Type 2 + Type 3 offshore). "
    "Right column: Random Forest model estimates (Vegetation combines vegetation and agriculture fires). "
    "2017 is marked with an open circle on the model annual column to denote the model training year. "
    "VIIRS Type 3 (offshore) detections are grouped with Type 2 (static land source) as 'static' "
    "for comparison purposes, since offshore detections are by definition non-vegetation, non-agricultural."
)

CAPTION_REGIONAL_MAP = (
    "Figure X. Gridded VIIRS static heat source detections (2018-2025) at 0.03 degree resolution "
    "for the Bakken Formation (ND), Permian Basin (TX/NM), and Eagle Ford Shale (TX). "
    "Left column: C2.04 static classifications (Type 2 + Type 3 offshore). "
    "Right column: RF model static heat source classifications. "
    "Cell color indicates cumulative detection count on a log scale. "
    "Region boundaries shown in black."
)

CAPTION_REGIONAL_LINES = (
    "Figure X. Annual VIIRS detections (2017-2025) for the Bakken Formation, Permian Basin, and Eagle Ford Shale. "
    "Left column: C2.04 standard product (Type 0 = Vegetation; Static = Type 2 + Type 3 offshore). "
    "Right column: Random Forest model estimates (Vegetation combines vegetation and agriculture fires). "
    "2017 is marked with an open circle on the model column to denote the model training year."
)


# ============================================================
# DATA LOADING (once, shared across all three figures)
# ============================================================
def load_all_years(years, region_bbox=None):
    """Load the merged file (model class + NEW C2.04 Type). If region_bbox is given
    (minlon, maxlon, minlat, maxlat), pre-filters rows to that box."""
    df = pd.read_csv(MERGED_PATH, usecols=['lat', 'lon', 'date', 'year', 'pred3', 'type_new'])
    df = df[df['year'].isin(list(years))].copy()

    if region_bbox is not None:
        minlon, maxlon, minlat, maxlat = region_bbox
        df = df[(df['lon'] >= minlon) & (df['lon'] <= maxlon) &
                (df['lat'] >= minlat) & (df['lat'] <= maxlat)].copy()

    df['month'] = pd.to_datetime(df['date']).dt.month
    df['Type'] = df['type_new'].fillna(-1).astype(int)
    df['pred_class'] = df['pred3'].map(CLASS_MAP)
    df = df.drop(columns=['date', 'type_new', 'pred3'])
    print(f"  Loaded {len(df):,} detections from merged file")
    return df


def is_c204_static(df):
    """VIIRS 'static' = Type 2 (static land source) + Type 3 (offshore) combined."""
    return df['Type'].isin(C204_STATIC_TYPES)


# ============================================================
# FIGURE 1: CONUS-WIDE TIME SERIES (2x2)
# ============================================================
def plot_conus_timeseries(all_df):
    print("\n" + "=" * 60)
    print("FIGURE 1: CONUS Time Series")
    print("=" * 60)

    c204_veg_df  = all_df[all_df['Type'] == 0]
    c204_stat_df = all_df[is_c204_static(all_df)]
    mod_veg_df   = all_df[all_df['pred_class'].isin(['vegetation_fire', 'agriculture_fire'])]
    mod_stat_df  = all_df[all_df['pred_class'] == 'static_heat_source']

    ann_c204_veg  = c204_veg_df.groupby('year').size().reindex(YEARS_FULL, fill_value=0) / 1000.0
    ann_c204_stat = c204_stat_df.groupby('year').size().reindex(YEARS_FULL, fill_value=0) / 1000.0
    ann_mod_veg   = mod_veg_df.groupby('year').size().reindex(YEARS_FULL, fill_value=0) / 1000.0
    ann_mod_stat  = mod_stat_df.groupby('year').size().reindex(YEARS_FULL, fill_value=0) / 1000.0

    months_arr = list(range(1, 13))

    def get_monthly_avg(df_sub):
        counts = df_sub.groupby(['year', 'month']).size().reset_index(name='count')
        avg = counts.groupby('month')['count'].mean()
        return avg.reindex(months_arr, fill_value=0) / 1000.0

    mon_c204_veg  = get_monthly_avg(c204_veg_df)
    mon_c204_stat = get_monthly_avg(c204_stat_df)
    mon_mod_veg   = get_monthly_avg(mod_veg_df)
    mon_mod_stat  = get_monthly_avg(mod_stat_df)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.patch.set_facecolor('white')

    col_titles = ["VIIRS standard product", "Model estimate"]
    years_list = list(YEARS_FULL)
    month_labels = [calendar.month_abbr[m] for m in months_arr]

    axes[0, 0].plot(years_list, ann_c204_veg, marker='o', color='green', linewidth=2.5, markersize=7)
    axes[0, 0].plot(years_list, ann_c204_stat, marker='o', color='black', linewidth=2.5, markersize=7)

    axes[0, 1].plot(years_list, ann_mod_veg, marker='o', color='green', linewidth=2.5, markersize=7, label='Vegetation')
    axes[0, 1].plot(years_list, ann_mod_stat, marker='o', color='black', linewidth=2.5, markersize=7, label='Static')

    if 2017 in years_list:
        idx_17 = years_list.index(2017)
        axes[0, 1].plot(2017, ann_mod_veg.iloc[idx_17], marker='o', color='green',
                        markerfacecolor='white', markersize=8, markeredgewidth=1.5, linestyle='None', zorder=5)
        axes[0, 1].plot(2017, ann_mod_stat.iloc[idx_17], marker='o', color='black',
                        markerfacecolor='white', markersize=8, markeredgewidth=1.5, linestyle='None', zorder=5)

    max_y_ann = max(ann_c204_veg.max(), ann_c204_stat.max(), ann_mod_veg.max(), ann_mod_stat.max())
    for ax in axes[0, :]:
        ax.set_ylim(0, max_y_ann * 1.1)
        ax.set_xticks(years_list)
        ax.set_xlabel("Year", fontsize=18, fontweight='bold')
    axes[0, 0].set_ylabel("Detections (x1000)", fontsize=18, fontweight='bold')

    axes[1, 0].plot(months_arr, mon_c204_veg, marker='o', color='green', linewidth=2.5, markersize=7)
    axes[1, 0].plot(months_arr, mon_c204_stat, marker='o', color='black', linewidth=2.5, markersize=7)
    axes[1, 1].plot(months_arr, mon_mod_veg, marker='o', color='green', linewidth=2.5, markersize=7)
    axes[1, 1].plot(months_arr, mon_mod_stat, marker='o', color='black', linewidth=2.5, markersize=7)

    max_y_mon = max(mon_c204_veg.max(), mon_c204_stat.max(), mon_mod_veg.max(), mon_mod_stat.max())
    for ax in axes[1, :]:
        ax.set_ylim(0, max_y_mon * 1.1)
        ax.set_xticks(months_arr)
        ax.set_xticklabels(month_labels)
        ax.set_xlabel("Month", fontsize=18, fontweight='bold')
    axes[1, 0].set_ylabel("Detections (x1000)", fontsize=18, fontweight='bold')

    row_titles = ["CONUS Annual", "CONUS Avg monthly"]
    for row in range(2):
        for col in range(2):
            ax = axes[row, col]
            ax.set_facecolor('white')
            ax.grid(True, alpha=0.3)
            ax.yaxis.set_major_formatter(mticker.StrMethodFormatter('{x:g}'))
            ax.tick_params(labelsize=17)
            panel_letter = f"{chr(97 + row * 2 + col)})"
            if col == 0 and row == 1:
                combined_text = f"{panel_letter}  {row_titles[row]}"
                ax.text(0.02, 0.96, combined_text, transform=ax.transAxes,
                        fontsize=19, fontweight='bold', ha='left', va='top',
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.9, pad=3))
            else:
                ax.text(0.02, 0.96, panel_letter, transform=ax.transAxes,
                        fontsize=17, fontweight='bold', ha='left', va='top',
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.9, pad=3))
                if col == 0 and row == 0:
                    ax.text(0.98, 0.96, row_titles[row], transform=ax.transAxes,
                            fontsize=19, fontweight='bold', ha='right', va='top',
                            bbox=dict(facecolor='white', edgecolor='none', alpha=0.9, pad=3))
            if row == 0:
                ax.set_title(col_titles[col], fontsize=18, fontweight='bold', pad=10)

    axes[0, 1].legend(loc='upper right', fontsize=17, frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout(pad=2.0)

    out_path = SAVE_DIR / 'CONUS_timeseries'
    fig.savefig(out_path.with_suffix('.pdf'), dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(out_path.with_suffix('.png'), dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved: {out_path}.pdf/.png")
    print("\n" + "=" * 80)
    print(CAPTION_CONUS_TS)
    print("=" * 80)
    plt.show()


# ============================================================
# FIGURE 2: REGIONAL GRIDDED STATIC MAPS (2018-2025)
# ============================================================
def plot_regional_static_maps(all_df, region_gdfs):
    print("\n" + "=" * 60)
    print("FIGURE 2: Regional Gridded Static Detections")
    print("=" * 60)

    df_regional = all_df[all_df['year'].isin(YEARS_REGIONAL)].copy()
    c204_static  = df_regional[is_c204_static(df_regional)].copy()
    model_static = df_regional[df_regional['pred_class'] == 'static_heat_source'].copy()
    print(f"C2.04 static (incl. offshore): {len(c204_static):,}  Model static: {len(model_static):,}")

    PAD = {"Bakken Formation": 0.15, "Permian Basin": 0.25, "Eagle Ford Shale": 0.20}
    region_bounds = {}
    for name, gdf in region_gdfs.items():
        b = gdf.total_bounds
        pad = PAD.get(name, 0.20)
        region_bounds[name] = (b[0]-pad, b[2]+pad, b[1]-pad, b[3]+pad)

    def make_grid(df, bounds, res=GRID_RES):
        minlon, maxlon, minlat, maxlat = bounds
        lon_bins = np.arange(minlon, maxlon + res, res)
        lat_bins = np.arange(minlat, maxlat + res, res)
        sub = df[(df['lon'] >= minlon) & (df['lon'] <= maxlon) &
                 (df['lat'] >= minlat) & (df['lat'] <= maxlat)].copy()
        grid = np.zeros((len(lat_bins)-1, len(lon_bins)-1))
        if len(sub) > 0:
            li = np.clip(np.digitize(sub['lat'].values, lat_bins) - 1, 0, grid.shape[0]-1)
            lo = np.clip(np.digitize(sub['lon'].values, lon_bins) - 1, 0, grid.shape[1]-1)
            np.add.at(grid, (li, lo), 1)
        return grid, lon_bins, lat_bins

    all_maxes = []
    for name, bounds in region_bounds.items():
        for det_df in [c204_static, model_static]:
            g, _, _ = make_grid(det_df, bounds)
            if g.max() > 0:
                all_maxes.append(g.max())
    global_vmax = max(all_maxes)
    norm = LogNorm(vmin=1, vmax=global_vmax)
    print(f"  Global vmax: {global_vmax:.0f}")

    height_ratios = []
    TITLE_HEIGHT_SCALAR = 1.8
    for name, _ in REGIONS_ORDERED:
        minlon, maxlon, minlat, maxlat = region_bounds[name]
        geo_aspect = (maxlat - minlat) / (maxlon - minlon)
        height_ratios.append(TITLE_HEIGHT_SCALAR)
        height_ratios.append(10.0 * geo_aspect)

    col_titles = ["VIIRS Standard Product — Static", "Model Estimate — Static"]
    N_REGIONS = len(REGIONS_ORDERED)

    fig = plt.figure(figsize=(12, 16), facecolor='white')
    gs = GridSpec(N_REGIONS * 2, 2, figure=fig, height_ratios=height_ratios,
                  hspace=0.0, wspace=0.0, left=0.08, right=0.96, top=0.94, bottom=0.08)

    def fmt_lon(x, pos): return f"{abs(x):.1f}{'W' if x < 0 else 'E'}"
    def fmt_lat(x, pos): return f"{abs(x):.1f}{'N' if x >= 0 else 'S'}"

    for row_idx, (region_name, region_gdf) in enumerate(region_gdfs.items()):
        title_row = row_idx * 2
        map_row   = row_idx * 2 + 1
        minlon, maxlon, minlat, maxlat = region_bounds[region_name]

        ax_title = fig.add_subplot(gs[title_row, :])
        ax_title.axis('off')
        if row_idx == 0:
            ax_title.text(0.25, 0.82, col_titles[0], transform=ax_title.transAxes,
                          fontsize=16, fontweight='bold', ha='center', va='center')
            ax_title.text(0.75, 0.82, col_titles[1], transform=ax_title.transAxes,
                          fontsize=16, fontweight='bold', ha='center', va='center')
            ax_title.text(0.5, 0.22, region_name, transform=ax_title.transAxes,
                          fontsize=16, fontweight='bold', ha='center', va='center')
        else:
            ax_title.text(0.5, 0.30, region_name, transform=ax_title.transAxes,
                          fontsize=16, fontweight='bold', ha='center', va='center')

        for col, det_df in enumerate([c204_static, model_static]):
            ax = fig.add_subplot(gs[map_row, col])
            grid, lon_bins, lat_bins = make_grid(det_df, (minlon, maxlon, minlat, maxlat))
            grid_masked = np.ma.masked_where(grid == 0, grid)
            ax.pcolormesh(lon_bins, lat_bins, grid_masked, cmap=cmap_bp, norm=norm, shading='auto')
            region_gdf.boundary.plot(ax=ax, color='black', linewidth=1.5, zorder=5)
            ax.set_xlim(minlon, maxlon)
            ax.set_ylim(minlat, maxlat)
            ax.set_facecolor('white')
            ax.set_aspect('equal', adjustable='box')
            if col == 0:
                ax.set_anchor('E')
            else:
                ax.set_anchor('W')
                ax.tick_params(labelleft=False)
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_lon))
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_lat))
            ax.xaxis.set_major_locator(mticker.MaxNLocator(4, prune='both'))
            ax.yaxis.set_major_locator(mticker.MaxNLocator(4, prune='both'))
            ax.tick_params(labelsize=13)
            panel_letter = f"{chr(97 + row_idx * 2 + col)})"
            ax.text(0.03, 0.04, panel_letter, transform=ax.transAxes,
                    fontsize=15, fontweight='bold', ha='left', va='bottom',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=2))

        print(f"  Plotted {region_name}")

    sm = plt.cm.ScalarMappable(cmap=cmap_bp, norm=norm)
    sm.set_array([])
    cbar_ax = fig.add_axes([0.22, 0.035, 0.56, 0.016])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cbar.set_label("Static heat source detections per cell", fontsize=19, labelpad=8)   # FIX (Fig 10): 21 pt - 2 = 19 pt
    cbar.ax.tick_params(labelsize=13)   # FIX (Fig 10): tick labels 12 pt -> 13 pt

    out_path = SAVE_DIR / 'regional_static_detections_v2'   # FIX: _v2 so the original is kept
    fig.savefig(out_path.with_suffix('.pdf'), dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(out_path.with_suffix('.png'), dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved: {out_path}.pdf/.png")
    print("\n" + "=" * 80)
    print(CAPTION_REGIONAL_MAP)
    print("=" * 80)
    plt.show()


# ============================================================
# FIGURE 3: REGIONAL ANNUAL TIME SERIES LINES (2017-2025)
# ============================================================
def plot_regional_lines(all_df, region_gdfs):
    print("\n" + "=" * 60)
    print("FIGURE 3: Regional Annual Time Series")
    print("=" * 60)

    pts = gpd.GeoDataFrame(all_df, geometry=gpd.points_from_xy(all_df.lon, all_df.lat), crs="EPSG:4326")

    results = {}
    for name, gdf in region_gdfs.items():
        joined = gpd.sjoin(pts, gdf[['geometry']], predicate='within')

        c204_veg  = joined[joined['Type'] == 0].groupby('year').size()
        c204_stat = joined[is_c204_static(joined)].groupby('year').size()
        mod_veg   = joined[joined['pred_class'].isin(['vegetation_fire', 'agriculture_fire'])].groupby('year').size()
        mod_stat  = joined[joined['pred_class'] == 'static_heat_source'].groupby('year').size()

        results[name] = {
            'c204_veg':  c204_veg.reindex(YEARS_FULL, fill_value=0) / 1000.0,
            'c204_stat': c204_stat.reindex(YEARS_FULL, fill_value=0) / 1000.0,
            'mod_veg':   mod_veg.reindex(YEARS_FULL, fill_value=0) / 1000.0,
            'mod_stat':  mod_stat.reindex(YEARS_FULL, fill_value=0) / 1000.0,
        }

    col_titles = ["VIIRS Standard Product", "Model Estimate"]
    years_arr = list(YEARS_FULL)
    N_REGIONS = len(REGIONS_ORDERED)

    TITLE_HEIGHT_SCALAR = 1.8
    PLOT_HEIGHT_SCALAR = 10.0
    height_ratios = []
    for _ in range(N_REGIONS):
        height_ratios.append(TITLE_HEIGHT_SCALAR)
        height_ratios.append(PLOT_HEIGHT_SCALAR)

    fig = plt.figure(figsize=(14, 16), facecolor='white')
    gs = GridSpec(N_REGIONS * 2, 2, figure=fig, height_ratios=height_ratios,
                  hspace=0.0, wspace=0.0, left=0.09, right=0.96, top=0.94, bottom=0.08)

    for row_idx, (region_name, data) in enumerate(results.items()):
        title_row = row_idx * 2
        map_row   = row_idx * 2 + 1

        ax_title = fig.add_subplot(gs[title_row, :])
        ax_title.axis('off')
        if row_idx == 0:
            ax_title.text(0.25, 0.82, col_titles[0], transform=ax_title.transAxes,
                          fontsize=20, fontweight='bold', ha='center', va='center')
            ax_title.text(0.75, 0.82, col_titles[1], transform=ax_title.transAxes,
                          fontsize=20, fontweight='bold', ha='center', va='center')
            ax_title.text(0.5, 0.22, region_name, transform=ax_title.transAxes,
                          fontsize=18, fontweight='bold', ha='center', va='center')
        else:
            ax_title.text(0.5, 0.30, region_name, transform=ax_title.transAxes,
                          fontsize=18, fontweight='bold', ha='center', va='center')

        max_y = max(data['c204_veg'].max(), data['c204_stat'].max(),
                    data['mod_veg'].max(), data['mod_stat'].max())
        row_ylim = (0, max_y * 1.1)

        ax_c = fig.add_subplot(gs[map_row, 0])
        ax_m = fig.add_subplot(gs[map_row, 1])

        ax_c.plot(years_arr, data['c204_veg'], marker='o', color='green', linewidth=2.5, markersize=7)
        ax_c.plot(years_arr, data['c204_stat'], marker='o', color='black', linewidth=2.5, markersize=7)

        v_label = 'Vegetation' if row_idx == 0 else None
        s_label = 'Static' if row_idx == 0 else None
        ax_m.plot(years_arr, data['mod_veg'], marker='o', color='green', linewidth=2.5, markersize=7, label=v_label)
        ax_m.plot(years_arr, data['mod_stat'], marker='o', color='black', linewidth=2.5, markersize=7, label=s_label)

        if 2017 in years_arr:
            idx_17 = years_arr.index(2017)
            ax_m.plot(2017, data['mod_veg'].iloc[idx_17], marker='o', color='green',
                      markerfacecolor='white', markersize=8, markeredgewidth=1.5, linestyle='None', zorder=5)
            ax_m.plot(2017, data['mod_stat'].iloc[idx_17], marker='o', color='black',
                      markerfacecolor='white', markersize=8, markeredgewidth=1.5, linestyle='None', zorder=5)

        if row_idx == 0:
            ax_m.legend(loc='upper right', fontsize=16, frameon=True, facecolor='white', framealpha=0.9)

        for col_idx, ax in enumerate([ax_c, ax_m]):
            ax.set_ylim(row_ylim)
            ax.set_facecolor('white')
            ax.grid(True, alpha=0.3, color='gray', linestyle=':')
            ax.yaxis.set_major_formatter(mticker.StrMethodFormatter('{x:g}'))
            ax.tick_params(labelsize=15, direction='in', length=5)
            ax.set_xticks(years_arr)
            if row_idx < 2:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Year", fontsize=16, fontweight='bold', labelpad=10)
            if col_idx == 1:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel("Detections (x1000)", fontsize=16, fontweight='bold')
            panel_letter = f"{chr(97 + row_idx * 2 + col_idx)})"
            ax.text(0.02, 0.95, panel_letter, transform=ax.transAxes,
                    fontsize=16, fontweight='bold', ha='left', va='top',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=2))

        print(f"  Plotted {region_name}")

    out_path = SAVE_DIR / 'regional_timeseries'
    fig.savefig(out_path.with_suffix('.pdf'), dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(out_path.with_suffix('.png'), dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved: {out_path}.pdf/.png")
    print("\n" + "=" * 80)
    print(CAPTION_REGIONAL_LINES)
    print("=" * 80)
    plt.show()


# ============================================================
# EXECUTION
# ============================================================
print("Loading shapefiles...")
region_gdfs = {}
for name, path in REGIONS_ORDERED:
    gdf = gpd.read_file(path).to_crs("EPSG:4326")
    if name == "Bakken Formation":
        gdf_ea = gdf.to_crs("ESRI:102003")
        gdf["area_km2"] = gdf_ea.geometry.area / 1e6
        gdf = gdf[gdf["area_km2"] > 1].copy()
        gdf = gdf.loc[[gdf["area_km2"].idxmax()]]
    region_gdfs[name] = gdf
    print(f"  {name}: loaded")

print("\nLoading merged detections (2017-2025, reused across all 3 figures)...")
all_df = load_all_years(YEARS_FULL)

if all_df.empty:
    print("No data loaded -- check MERGED_PATH.")
else:
    # FIX: only Figure 10 is regenerated; the other two figures in this cell are unchanged
    # plot_conus_timeseries(all_df)
    plot_regional_static_maps(all_df, region_gdfs)
    # plot_regional_lines(all_df, region_gdfs)
    print(f"\nAll figures saved to: {SAVE_DIR}")
