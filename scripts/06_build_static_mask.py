# Source: '1.21.26 model static mask.ipynb', cell 44
# Changes from the notebook: local paths moved to configs/paths.yaml; some comments and console messages reworded (no logic changes).
import pandas as pd
import numpy as np
import geopandas as gpd
import rasterio
from rasterio import features
from shapely.geometry import shape, Point
from pathlib import Path
from typing import Iterable

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import path

# =========================
# CONFIGURATION
# =========================
MODEL_DIR = path('ml_data_dir') / 'models' / '10_features_grouped_stratified_FINAL'
PREDICTIONS_DIR = MODEL_DIR / 'predictions'
OUTPUT_DIR = MODEL_DIR / 'static_masks'
OUTPUT_RESOLUTION = 0.01  # Degrees (~1km)


def create_clustered_polygons(
    df: pd.DataFrame,
    out_path: Path,
    resolution: float = 0.01,
    buffer_deg: float = 0.005
):
    if df.empty:
        print("[WARN] No data to polygonize.")
        return

    # Shift corners to centers so each point lands in the correct pixel
    center_lon = df['lon_grid'] + resolution / 2
    center_lat = df['lat_grid'] + resolution / 2

    west  = df['lon_grid'].min()
    east  = df['lon_grid'].max() + resolution
    south = df['lat_grid'].min()
    north = df['lat_grid'].max() + resolution

    width  = int(round((east - west) / resolution))
    height = int(round((north - south) / resolution))

    transform = rasterio.transform.from_bounds(west, south, east, north, width, height)

    print(f"\n[INFO] Creating Polygons...")
    print(f"       Grid: {width}x{height} pixels | Resolution: {resolution}")

    # Direct array indexing — faster than rasterizing Point objects
    cols = ((center_lon - west) / resolution).astype(int)
    rows = ((north - center_lat) / resolution).astype(int)

    mask = np.zeros((height, width), dtype=np.uint8)
    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    mask[rows[valid], cols[valid]] = 1

    # Extract geometries from the base grid
    shapes_gen = features.shapes(mask, transform=transform)
    geometries = [shape(geom) for geom, val in shapes_gen if val == 1]

    if not geometries:
        print("[WARN] No polygons created.")
        return

    gdf = gpd.GeoDataFrame({'geometry': geometries}, crs="EPSG:4326")

    # Apply the vector buffer if > 0 (join_style=2 keeps corners relatively square)
    if buffer_deg > 0:
        print(f"       Buffering geometries by {buffer_deg} degrees...")
        gdf['geometry'] = gdf.geometry.buffer(buffer_deg, join_style=2)

    # Merge touching/overlapping polygons
    print(f"       Dissolving overlapping polygons...")
    gdf = gdf.dissolve().explode(index_parts=False).reset_index(drop=True)

    # Summary stats
    gdf_proj = gdf.to_crs(epsg=5070)
    gdf['area_km2'] = gdf_proj.area / 1e6
    print(f"       Created {len(gdf)} clusters | Total area: {gdf['area_km2'].sum():.1f} km²")

    gdf.to_file(out_path)
    print(f"[INFO] Saved {out_path}")


def build_static_mask(
   years: Iterable[int],
   min_years_static: int = 4,
   min_months_static: int = 24,
   output_prefix: str = 'CONUS',
   buffer_deg: float = 0.005
):
   years = list(years)
   static_records = []

   print(f"\n--- Processing {min(years)}-{max(years)} ---")

   for y in years:
       pred_path = PREDICTIONS_DIR / f'predictions_CONUS_{y}_mean_cell.csv'
       if not pred_path.exists():
           print(f"[WARN] Missing predictions for {y}: {pred_path}")
           continue

       df_y = pd.read_csv(pred_path, low_memory=False)
       if 'pred_class' not in df_y.columns:
           print(f"[WARN] No 'pred_class' column in {y} predictions. Skipping.")
           continue

       if 'month' not in df_y.columns:
           if 'date' in df_y.columns:
               df_y['month'] = pd.to_datetime(df_y['date']).dt.month
           else:
               print(f"[ERROR] Skipping {y}: No 'date' column found.")
               continue

       static_y = (
           df_y[df_y['pred_class'] == 'static_heat_source']
           [['grid_cell_key', 'lat_grid', 'lon_grid', 'month']]
           .assign(year=y)
       )
       print(f"  {y}: {len(static_y):,} static detections")
       static_records.append(static_y)

   if not static_records:
       print("[ERROR] No static records found.")
       return

   all_static = pd.concat(static_records, ignore_index=True)

   print(f"\n[INFO] Calculating monthly and yearly persistence...")

   all_static_unique = all_static.drop_duplicates(subset=["grid_cell_key", "year", "month"])

   static_persistence = (
       all_static_unique
       .groupby(["grid_cell_key", "lat_grid", "lon_grid"], as_index=False)
       .agg(
           total_months_static=("month", "count"),
           unique_years_static=("year", "nunique")
       )
   )

   robust_static = static_persistence[
       (static_persistence["total_months_static"] >= min_months_static) &
       (static_persistence["unique_years_static"] >= min_years_static)
   ].copy()

   print(f"[INFO] Initial cells flagged as static: {len(static_persistence):,}")
   print(f"[INFO] Robust cells (>= {min_months_static} months AND >= {min_years_static} years): {len(robust_static):,}")

   OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

   # Updated file naming convention to reflect the buffer degree
   out_shp = OUTPUT_DIR / (
       f"static_mask_{output_prefix}_{min(years)}_{max(years)}_"
       f"{min_years_static}yr_{min_months_static}mo_buf{buffer_deg}.shp"
   )

   create_clustered_polygons(
       robust_static,
       out_shp,
       resolution=OUTPUT_RESOLUTION,
       buffer_deg=buffer_deg
   )


if __name__ == "__main__":
   years = list(range(2017, 2026))  # 2017–2025
   
   # The notebook ran these three variants one at a time (two were left commented out);
   # 09_static_mask_fn_analysis.py compares all three, so all are built here.
   build_static_mask(years, min_years_static=0, min_months_static=10, buffer_deg=0.005)
   build_static_mask(years, min_years_static=0, min_months_static=10, buffer_deg=0.0)
   build_static_mask(years, min_years_static=0, min_months_static=10, buffer_deg=0.01)
