# Source: '1.21.26 model static mask.ipynb', cell 46
# Extracted verbatim; only hardcoded local paths were replaced with configs/paths.yaml lookups.
# fn_analysis_fixed_mask.py
import pandas as pd
import geopandas as gpd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import path

# ==========================================
# CONFIG
# ==========================================
#YEARS = range(2018, 2023)  # 2018–2022

WFIGS_PATH = path('wfigs_perimeters_shp')
MTBS_PATH  = path('mtbs_perimeters_shp')

MODEL_DIR = path('ml_data_dir') / 'models' / '10_features_grouped_stratified_FINAL'
PRED_DIR  = MODEL_DIR / "predictions"
MASK_DIR  = MODEL_DIR / "static_masks"

# Short label: mask file
MASKS = {
    "buf0":     MASK_DIR / "static_mask_CONUS_2017_2025_0yr_10mo_buf0.0.shp",
    "buf0.005": MASK_DIR / "static_mask_CONUS_2017_2025_0yr_10mo_buf0.005.shp",
    "buf0.01":  MASK_DIR / "static_mask_CONUS_2017_2025_0yr_10mo_buf0.01.shp",
}

WFIGS_START_COL = 'attr_Fir_7'
WFIGS_END_COL   = 'attr_Conta'
MTBS_START_COL  = 'ig_date'
VIIRS_DATE_COL = 'date'

OUT_CSV = path('outputs_dir') / 'fn_analysis_fixed_mask_2019_2022.csv'
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

YEARS = range(2019, 2023)  # 2019–2022
PRE_IGNITION_DAYS  = 15
POST_IGNITION_DAYS = 90


def load_wfigs() -> gpd.GeoDataFrame:
    print("Loading WFIGS...")
    gdf = gpd.read_file(WFIGS_PATH).to_crs("EPSG:4326")
    gdf['start_date'] = pd.to_datetime(gdf[WFIGS_START_COL], errors='coerce').dt.tz_localize(None)
    gdf['end_date']   = gdf['start_date'] + pd.Timedelta(days=POST_IGNITION_DAYS)
    gdf['start_date'] = gdf['start_date'] - pd.Timedelta(days=PRE_IGNITION_DAYS)
    gdf = gdf[['start_date', 'end_date', 'geometry']].dropna(subset=['start_date'])
    print(f"  WFIGS: {len(gdf):,} perimeters")
    return gdf


def load_mtbs() -> gpd.GeoDataFrame:
    print("Loading MTBS...")
    gdf = gpd.read_file(MTBS_PATH).to_crs("EPSG:4326")
    gdf['start_date'] = pd.to_datetime(gdf[MTBS_START_COL], errors='coerce').dt.tz_localize(None)
    gdf['end_date']   = gdf['start_date'] + pd.Timedelta(days=POST_IGNITION_DAYS)
    gdf['start_date'] = gdf['start_date'] - pd.Timedelta(days=PRE_IGNITION_DAYS)
    gdf = gdf[['start_date', 'end_date', 'geometry']].dropna(subset=['start_date'])
    print(f"  MTBS: {len(gdf):,} perimeters")
    return gdf


def load_viirs(year):
    """Read one year of predictions once; shared across sources and masks."""
    viirs_csv = PRED_DIR / f"predictions_CONUS_{year}_mean_cell.csv"
    if not viirs_csv.exists():
        print(f"  [WARN] Missing VIIRS file: {viirs_csv.name}")
        return None
    viirs_df = pd.read_csv(viirs_csv, low_memory=False)
    viirs_df.rename(columns={'Lat': 'lat', 'Lon': 'lon'}, inplace=True, errors='ignore')
    viirs_df['date'] = pd.to_datetime(viirs_df[VIIRS_DATE_COL], errors='coerce').dt.tz_localize(None)
    viirs_gdf = gpd.GeoDataFrame(
        viirs_df,
        geometry=gpd.points_from_xy(viirs_df['lon'], viirs_df['lat']),
        crs="EPSG:4326"
    )
    viirs_gdf = viirs_gdf[viirs_gdf['date'].dt.year == year]
    return viirs_gdf if len(viirs_gdf) else None


def true_detections(year, perims, viirs_gdf):
    """Return (n_perimeters, detections inside an active perimeter)."""
    perims_year = perims[
        (perims['start_date'].dt.year <= year) &
        (perims['end_date'].dt.year >= year)
    ].copy()
    if len(perims_year) == 0 or viirs_gdf is None:
        return len(perims_year), None

    inside = gpd.sjoin(viirs_gdf, perims_year, how="inner", predicate="intersects")
    true_wf = inside[
        (inside['date'] >= inside['start_date']) &
        (inside['date'] <= inside['end_date'])
    ]
    true_wf = true_wf[~true_wf.index.duplicated(keep='first')]
    true_wf = true_wf.drop(columns=['index_right', 'start_date', 'end_date'], errors='ignore')
    return len(perims_year), (true_wf if len(true_wf) else None)


def main():
    print("=" * 75)
    print("   FIXED-MASK FN ANALYSIS (cumulative masks 2017–2025, eval 2019–2022)")
    print("=" * 75)

    wfigs = load_wfigs()
    mtbs  = load_mtbs()

    print("\nLoading masks...")
    masks = {}
    for label, path in MASKS.items():
        masks[label] = gpd.read_file(path).to_crs("EPSG:4326")[['geometry']]
        print(f"  {label:<9} {len(masks[label]):,} polygons  ({path.name})")

    rows = []
    for year in YEARS:
        print(f"\n--- {year} ---")
        viirs_gdf = load_viirs(year)
        for src_name, src_gdf in [("MTBS", mtbs), ("WFIGS", wfigs)]:
            n_perims, true_wf = true_detections(year, src_gdf, viirs_gdf)
            total_true = 0 if true_wf is None else len(true_wf)
            row = {"Year": year, "Source": src_name,
                   "Perimeters": n_perims, "True_Wildfires": total_true}

            msg = f"  [{src_name:<5}] perims={n_perims:>6,}  true_dets={total_true:>8,}"
            for label, mask_gdf in masks.items():
                if total_true == 0:
                    fn = 0
                else:
                    masked = gpd.sjoin(true_wf, mask_gdf, how="inner", predicate="intersects")
                    fn = masked.index.nunique()
                rate = fn / total_true * 100 if total_true else 0.0
                row[f"FN_{label}"] = fn
                row[f"FN_Rate_{label}"] = rate
                msg += f"  {label}: {fn:,} ({rate:.3f}%)"
            print(msg)
            rows.append(row)

    df = pd.DataFrame(rows)

    # Totals per source (rates recomputed from summed counts)
    total_rows = []
    for src in ["MTBS", "WFIGS"]:
        sub = df[df["Source"] == src]
        tt = sub["True_Wildfires"].sum()
        tr = {"Year": f"{min(YEARS)}-{max(YEARS)}", "Source": src,
              "Perimeters": sub["Perimeters"].sum(), "True_Wildfires": tt}
        for label in masks:
            tfn = sub[f"FN_{label}"].sum()
            tr[f"FN_{label}"] = tfn
            tr[f"FN_Rate_{label}"] = tfn / tt * 100 if tt else 0.0
        total_rows.append(tr)
    df = pd.concat([df, pd.DataFrame(total_rows)], ignore_index=True)

    col_order = ["Year", "Source", "Perimeters", "True_Wildfires"]
    for label in masks:
        col_order += [f"FN_{label}", f"FN_Rate_{label}"]
    df = df[col_order]

    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved: {OUT_CSV}")

    print("\nTotals:")
    for tr in total_rows:
        parts = "  ".join(f"{l}: {tr[f'FN_{l}']:,} ({tr[f'FN_Rate_{l}']:.3f}%)" for l in masks)
        print(f"  {tr['Source']:<5} dets={tr['True_Wildfires']:,}  {parts}")


if __name__ == "__main__":
    main()
