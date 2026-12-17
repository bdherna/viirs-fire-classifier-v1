# Source: 'training_script_agri_2026 (1).ipynb', cell 13 (identical to 'deployment script agri 2026 (1).ipynb', cell 43)
# Changes from the notebook: local paths moved to configs/paths.yaml; some comments and console messages reworded (no logic changes).
#!/usr/bin/env python3
"""
Create ML-ready fire detection datasets from a single yearly VIIRS CSV.

Base MTBS/static dataset:
- vegetation_fire (positive): detections inside MTBS perimeters (target year),
  and NOT inside static or GHS buffers.
- static_heat_source (negative): detections inside static/industrial buffers
  or GHS built-up mask, and NOT inside MTBS perimeters.

Inclusion / exclusion rules for the base dataset:
- Keep only detections that fall in at least one of:
   * buffered statics
   * GHS built-up mosaic
   * MTBS perimeters for the target year
- Exclude any detections that:
   * are in none of the above; OR
   * are inside MTBS AND inside static/ghs (conflicting labels).

Additional agriculture-aware dataset:
- training_fires_agri_gdf: three mutually exclusive classes:
   * vegetation_fire (MTBS-only fires)
   * static_heat_source
   * agriculture_fire (in USDA CDL agricultural mask)
 - Detections that fall in more than one of {static, MTBS, agriculture} are
   excluded from this agriculture-aware dataset so the classes do not overlap.
 - .005 degree buffer around eligible pixels

Inputs:
- Single CSV of VIIRS detections (e.g., viirs_detections_2017.csv)
- Static sources CSVs
- MTBS Perimeters (Shapefile)
- GHS Built-up Rasters
- USDA Cropland Data Layer (CDL) GeoTIFF
"""

import os
import json
from typing import Tuple, Optional, List, Dict
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.enums import Resampling as R
import scipy.ndimage as ndi
from shapely.geometry import box
import tempfile

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import path, paths

# --------------------------
# CDL Crop Code Definitions
# --------------------------

# Row crops (1-60) + double crop rotations (225-254)
CDL_CROP_CODES = list(range(1, 61)) + list(range(225, 255))

CDL_CROP_NAMES = {
    1: "Corn", 2: "Cotton", 3: "Rice", 4: "Sorghum", 5: "Soybeans",
    6: "Sunflower", 10: "Peanuts", 11: "Tobacco", 12: "Sweet Corn",
    13: "Pop/Orn Corn", 14: "Mint", 21: "Barley", 22: "Durum Wheat",
    23: "Spring Wheat", 24: "Winter Wheat", 25: "Other Small Grains",
    26: "Dbl Crop WinWht/Soybeans", 27: "Rye", 28: "Oats", 29: "Millet",
    30: "Speltz", 31: "Canola", 32: "Flaxseed", 33: "Safflower",
    34: "Rape Seed", 35: "Mustard", 36: "Alfalfa", 37: "Other Hay/Non Alfalfa",
    38: "Camelina", 39: "Buckwheat", 41: "Sugarbeets", 42: "Dry Beans",
    43: "Potatoes", 44: "Other Crops", 45: "Sugarcane", 46: "Sweet Potatoes",
    47: "Misc Vegs & Fruits", 48: "Watermelons", 49: "Onions",
    50: "Cucumbers", 51: "Chick Peas", 52: "Lentils", 53: "Peas",
    54: "Tomatoes", 55: "Caneberries", 56: "Hops", 57: "Herbs",
    58: "Clover/Wildflowers", 59: "Sod/Grass Seed", 60: "Switchgrass",
    225: "Dbl Crop WinWht/Corn", 226: "Dbl Crop Oats/Corn",
    227: "Lettuce", 228: "Dbl Crop Triticale/Corn",
    229: "Pumpkins", 230: "Dbl Crop Lettuce/Durum Wht",
    231: "Dbl Crop Lettuce/Cantaloupe", 232: "Dbl Crop Lettuce/Cotton",
    233: "Dbl Crop Lettuce/Barley", 234: "Dbl Crop Durum Wht/Sorghum",
    235: "Dbl Crop Barley/Sorghum", 236: "Dbl Crop WinWht/Sorghum",
    237: "Dbl Crop Barley/Corn", 238: "Dbl Crop WinWht/Cotton",
    239: "Dbl Crop Soybeans/Cotton", 240: "Dbl Crop Soybeans/Oats",
    241: "Dbl Crop Corn/Soybeans", 242: "Blueberries", 243: "Cabbage",
    244: "Cauliflower", 245: "Celery", 246: "Radishes", 247: "Turnips",
    248: "Eggplants", 249: "Gourds", 250: "Cranberries",
    254: "Dbl Crop Barley/Soybeans"
}

# --------------------------
# Helpers
# --------------------------

def normalize_latlon(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize latitude/longitude columns to 'lat'/'lon'."""
    cols_map = {c.lower(): c for c in df.columns}
    lat_candidates = [k for k in cols_map if k in ('lat', 'latitude', 'y')]
    lon_candidates = [k for k in cols_map if k in ('lon', 'longitude', 'x')]
    
    if not lat_candidates or not lon_candidates:
        return df
        
    rename_dict = {}
    if lat_candidates:
        rename_dict[cols_map[lat_candidates[0]]] = 'lat'
    if lon_candidates:
        rename_dict[cols_map[lon_candidates[0]]] = 'lon'
        
    return df.rename(columns=rename_dict)

def make_circular_struct(radius_px: int) -> np.ndarray:
    """Create a circular structuring element with given pixel radius."""
    r = int(max(0, radius_px))
    y, x = np.ogrid[-r:r+1, -r:r+1]
    mask = (x * x + y * y) <= (r * r)
    return mask.astype(bool)

def process_built_up_rasters(
    built_up_paths: List[str],
    height: int,
    width: int,
    transform,
    threshold: float,
    assume_percentage: bool = True,
    resampling: str = 'average'
) -> np.ndarray:
    """Process and mosaic multiple GHS built-up rasters to the target grid."""
    if not built_up_paths:
        return np.zeros((height, width), dtype=np.uint8)

    resamp = R.average if resampling == 'average' else R.bilinear
    combined = None

    for path in built_up_paths:
        if not os.path.exists(path):
            print(f"Built-up raster not found (skipping): {path}")
            continue

        try:
            with rasterio.open(path) as src:
                data = src.read(1)
                src_nodata = src.nodata
                dest = np.full((height, width), np.nan, dtype=np.float32)

                reproject(
                    source=data,
                    destination=dest,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs="EPSG:4326",
                    resampling=resamp,
                    src_nodata=src_nodata,
                    dst_nodata=np.nan
                )

                if combined is None:
                    combined = dest
                else:
                    combined = np.fmax(combined, dest)

        except Exception as e:
            print(f"Error processing built-up raster {path}: {e}")
            continue

    if combined is None:
        return np.zeros((height, width), dtype=np.uint8)

    th_percent = threshold if assume_percentage else (threshold * 100.0)
    mask = np.where(
        np.isnan(combined),
        0,
        (combined >= th_percent).astype(np.uint8)
    )
    return mask

def categorize_static_sources(combined_statics_df: pd.DataFrame) -> pd.DataFrame:
    """Add static source type categorization."""
    combined_statics_df = combined_statics_df.copy()
    combined_statics_df['static_source_type'] = 'unknown'

    if 'source' in combined_statics_df.columns:
        source_mapping = {
            'pv': 'solar_pv', 'gas_flare': 'gas_flare', 'power_plant': 'power_plant',
            'landfill': 'landfill', 'volcanoes': 'volcano', 'petroleum': 'petroleum'
        }
        for s, c in source_mapping.items():
            combined_statics_df.loc[combined_statics_df['source'] == s, 'static_source_type'] = c

    if 'type' in combined_statics_df.columns:
        type_mapping = {
            'gasflare': 'gas_flare', 'solar': 'solar_pv', 'Solar': 'solar_pv',
            'oilgas': 'oil_gas', 'coal': 'coal', 'Coal': 'coal', 'steel': 'steel',
            'cement': 'cement', 'Gas': 'gas_power', 'Oil': 'oil_power',
            'Biomass': 'biomass', 'Waste': 'waste', 'Geothermal': 'geothermal',
            'Cogeneration': 'cogeneration', 'Petcoke': 'petcoke'
        }
        for t, c in type_mapping.items():
            combined_statics_df.loc[combined_statics_df['type'] == t, 'static_source_type'] = c

    return combined_statics_df

def process_cdl_raster(
    cdl_path: str, height: int, width: int, transform
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Process USDA CDL: reclassify to binary crop mask, reproject to target grid.
    
    Returns:
        crop_fraction_pct: (H, W) float32 array, 0-100, fraction of cell that is cropland
        crop_category:     (H, W) uint8 array, nearest-neighbor CDL code per cell
    """
    print(f"  Using {len(CDL_CROP_CODES)} burnable crop codes (1-60, 225-254)")
    
    # --- Step 1: Block-wise reclassify to binary temp file ---
    tmp_file = tempfile.NamedTemporaryFile(suffix='.tif', delete=False)
    tmp_path = tmp_file.name
    tmp_file.close()

    with rasterio.open(cdl_path) as src:
        print(f"  CDL CRS: {src.crs}, shape: {src.width}x{src.height}")
        
        profile = src.profile.copy()
        profile.update(dtype='uint8', nodata=255)
        if 'compress' in profile:
            del profile['compress']

        print("  Reclassifying to binary crop mask (block-wise)...")
        with rasterio.open(tmp_path, 'w', **profile) as dst:
            for ji, window in src.block_windows(1):
                block = src.read(1, window=window)
                binary = np.isin(block, CDL_CROP_CODES).astype(np.uint8)
                dst.write(binary, 1, window=window)

    # --- Step 2: Reproject binary -> crop fraction (average) ---
    print("  Reprojecting crop fraction to target grid (average)...")
    crop_frac = np.full((height, width), np.nan, dtype=np.float32)
    with rasterio.open(tmp_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=crop_frac,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs="EPSG:4326",
            resampling=R.average,
            dst_nodata=np.nan
        )
    
    os.unlink(tmp_path)
    print("  Cleaned up temp file.")

    crop_fraction_pct = np.where(np.isnan(crop_frac), 0.0, crop_frac * 100.0)

    # --- Step 3: Reproject categories -> dominant crop code (nearest) ---
    print("  Reprojecting crop categories to target grid (nearest)...")
    crop_category = np.zeros((height, width), dtype=np.uint8)
    with rasterio.open(cdl_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=crop_category,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs="EPSG:4326",
            resampling=R.nearest,
            dst_nodata=0
        )

    return crop_fraction_pct, crop_category

# --------------------------
# Main Processing Function
# --------------------------

def create_ml_ready_fire_dataset(
    fire_detections_csv: str,
    static_sources_csv: str,
    additional_static_sources_csv: str,
    built_up_raster_paths: List[str],
    mtbs_perimeter_path: str,
    year: int,
    tile: str,
    output_dir: str,
    cell_size_degrees: float = 0.005,
    built_up_threshold: float = 20.0,
    built_up_assume_percentage: bool = True,
    built_up_resampling: str = 'average',
    buffer_pixels: int = 2,
    tile_bounds_lonlat: Optional[Tuple[float, float, float, float]] = None,
    builtup_only_type_distance_threshold_m: float = 1500.0,
    cdl_raster_path: Optional[str] = None,
    agriculture_threshold_percent: float = 20.0
):
    os.makedirs(output_dir, exist_ok=True)
    static_types_dir = os.path.join(output_dir, 'static_source_types')
    os.makedirs(static_types_dir, exist_ok=True)

    # --- 1. Load Fire Data from CSV ---
    print(f"Loading fire detection data from {fire_detections_csv}...")
    if not os.path.exists(fire_detections_csv):
        print(f"Error: CSV file not found at {fire_detections_csv}")
        return

    fires_df = pd.read_csv(fire_detections_csv)
    
    # Normalize Columns (Lat/Lon/Date)
    fires_df = fires_df.rename(columns=lambda x: x.strip().lower())
    col_map = {
        'latitude': 'Lat', 'lat': 'Lat',
        'longitude': 'Lon', 'lon': 'Lon',
        'acq_date': 'date', 'date': 'date', 'yyyymmdd': 'YYYYMMDD'
    }
    fires_df = fires_df.rename(columns=col_map)
    
    if 'Lat' not in fires_df.columns or 'Lon' not in fires_df.columns:
        raise ValueError("Fire CSV missing Latitude/Longitude columns.")

    # Handle Date
    if 'date' in fires_df.columns:
        fires_df['date'] = pd.to_datetime(fires_df['date'], errors='coerce')
    elif 'YYYYMMDD' in fires_df.columns:
        fires_df['date'] = pd.to_datetime(fires_df['YYYYMMDD'], format='%Y%m%d', errors='coerce')
    else:
        raise ValueError("Fire CSV missing valid Date column (acq_date or YYYYMMDD).")

    # Filter by Year
    fires_df = fires_df[fires_df['date'].dt.year == year].copy()
    print(f"Found {len(fires_df)} fire detections for year {year}.")
    
    if fires_df.empty:
        return

    # --- 2. Load Statics ---
    statics_df = normalize_latlon(pd.read_csv(static_sources_csv))
    additional_statics_df = normalize_latlon(pd.read_csv(additional_static_sources_csv))
    combined_statics_df = pd.concat([statics_df, additional_statics_df], ignore_index=True)
    combined_statics_df = categorize_static_sources(combined_statics_df)

    # --- 3. Build GeoDataFrames ---
    fires_gdf = gpd.GeoDataFrame(
        fires_df, geometry=gpd.points_from_xy(fires_df['Lon'], fires_df['Lat']), crs="EPSG:4326"
    )
    statics_gdf = gpd.GeoDataFrame(
        combined_statics_df, geometry=gpd.points_from_xy(combined_statics_df['lon'], combined_statics_df['lat']), crs="EPSG:4326"
    )
    
    # Clean geometry
    fires_gdf = fires_gdf[fires_gdf.geometry.notna() & (~fires_gdf.geometry.is_empty)]
    statics_gdf = statics_gdf[statics_gdf.geometry.notna() & (~statics_gdf.geometry.is_empty)]

    # --- 4. Load MTBS ---
    print(f"Loading MTBS perimeters from {mtbs_perimeter_path}...")
    mtbs_gdf = gpd.read_file(mtbs_perimeter_path)
    if mtbs_gdf.crs.to_epsg() != 4326:
        mtbs_gdf = mtbs_gdf.to_crs(epsg=4326)
    
    mtbs_gdf['Ig_Date'] = pd.to_datetime(mtbs_gdf['Ig_Date'], errors='coerce')
    mtbs_year = mtbs_gdf[mtbs_gdf['Ig_Date'].dt.year == year].copy()

    # --- 5. Establish Grid Extent (Dynamic) ---
    print("Calculating spatial extent...")
    if tile_bounds_lonlat:
        minx, miny, maxx, maxy = tile_bounds_lonlat
    else:
        bounds_list = [fires_gdf.total_bounds, statics_gdf.total_bounds]
        if not mtbs_year.empty:
            bounds_list.append(mtbs_year.total_bounds)
        
        full_bounds = np.array(bounds_list)
        minx = full_bounds[:, 0].min() - 0.1
        miny = full_bounds[:, 1].min() - 0.1
        maxx = full_bounds[:, 2].max() + 0.1
        maxy = full_bounds[:, 3].max() + 0.1

    width = max(1, int(np.ceil((maxx - minx) / cell_size_degrees)))
    height = max(1, int(np.ceil((maxy - miny) / cell_size_degrees)))
    transform = from_origin(minx, maxy, cell_size_degrees, cell_size_degrees)
    print(f"Grid dimensions: {width} x {height}")

    # --- 6. Create Spatial Masks ---
    print("Creating static masks...")
    if not statics_gdf.empty:
        statics_raster = rasterize(
            [(geom, 1) for geom in statics_gdf.geometry],
            out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8
        )
    else:
        statics_raster = np.zeros((height, width), dtype=np.uint8)

    struct = make_circular_struct(buffer_pixels)
    buffered_statics = ndi.binary_dilation(statics_raster, structure=struct).astype(np.uint8)

    built_up_raster = process_built_up_rasters(
        built_up_paths=built_up_raster_paths, height=height, width=width,
        transform=transform, threshold=built_up_threshold,
        assume_percentage=built_up_assume_percentage, resampling=built_up_resampling
    )

    print("Creating MTBS mask...")
    if not mtbs_year.empty:
        mtbs_raster = rasterize(
            [(geom, 1) for geom in mtbs_year.geometry],
            out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8
        )
    else:
        mtbs_raster = np.zeros((height, width), dtype=np.uint8)

    # --- USDA CDL Crops ---
    cdl_crop_fraction = None
    cdl_crop_category = None
    if cdl_raster_path:
        if os.path.exists(cdl_raster_path):
            print("Processing USDA CDL raster...")
            cdl_crop_fraction, cdl_crop_category = process_cdl_raster(
                cdl_raster_path, height, width, transform
            )
            print(f"  CDL crop fraction range: {cdl_crop_fraction.min():.1f}% – {cdl_crop_fraction.max():.1f}%")
        else:
            print(f"CDL raster not found (skipping): {cdl_raster_path}")

    fires_gdf_all = fires_gdf.copy()

    # --- 8. BASE DATASET: Classification (MTBS vs Static) ---
    print("Classifying Base Dataset...")
    fires_gdf['pixel_col'] = ((fires_gdf.geometry.x - minx) / cell_size_degrees).astype(int).clip(0, width - 1)
    fires_gdf['pixel_row'] = ((maxy - fires_gdf.geometry.y) / cell_size_degrees).astype(int).clip(0, height - 1)
    
    rows = fires_gdf['pixel_row'].to_numpy()
    cols = fires_gdf['pixel_col'].to_numpy()

    buffered_flag = (buffered_statics[rows, cols] == 1)
    builtup_flag = (built_up_raster[rows, cols] == 1)
    mtbs_flag = (mtbs_raster[rows, cols] == 1)

    in_any = buffered_flag | builtup_flag | mtbs_flag
    conflict = mtbs_flag & (buffered_flag | builtup_flag)
    keep_mask = in_any & (~conflict)

    fires_gdf = fires_gdf.loc[keep_mask].copy()
    
    # Reindex flags
    buffered_flag = buffered_flag[keep_mask]
    builtup_flag = builtup_flag[keep_mask]
    mtbs_flag = mtbs_flag[keep_mask]

    fires_gdf['in_static_buffer'] = buffered_flag.astype(np.uint8)
    fires_gdf['in_built_up'] = builtup_flag.astype(np.uint8)
    fires_gdf['in_mtbs'] = mtbs_flag.astype(np.uint8)

    fires_gdf['classification'] = np.where(
        mtbs_flag & ~(buffered_flag | builtup_flag), "vegetation_fire", "static_heat_source"
    )
    fires_gdf['is_positive'] = (fires_gdf['classification'] == "vegetation_fire").astype(np.uint8)

    # --- 9. Static Source Type Assignment ---
    print("Assigning static source types...")
    fires_gdf['static_source_type'] = 'none'
    
    # 9.1 Buffered (Nearest, no threshold)
    buf_idx = fires_gdf.index[(fires_gdf['classification']=='static_heat_source') & (fires_gdf['in_static_buffer']==1)]
    if len(buf_idx) and not statics_gdf.empty:
        joined = gpd.sjoin_nearest(fires_gdf.loc[buf_idx, ['geometry']].reset_index(), statics_gdf[['geometry', 'static_source_type']], how='left')
        fires_gdf.loc[joined['index'], 'static_source_type'] = joined['static_source_type'].values

    # 9.2 Built-up Only (Nearest, WITH threshold)
    bu_only_idx = fires_gdf.index[(fires_gdf['classification']=='static_heat_source') & (fires_gdf['in_built_up']==1) & (fires_gdf['in_static_buffer']==0)]
    if len(bu_only_idx) and not statics_gdf.empty:
        left = fires_gdf.loc[bu_only_idx, ['geometry']].to_crs(3857).reset_index()
        right = statics_gdf[['geometry', 'static_source_type']].to_crs(3857)
        joined = gpd.sjoin_nearest(left, right, how='left', distance_col='dist_m')
        
        valid = (joined['dist_m'] <= builtup_only_type_distance_threshold_m)
        fires_gdf.loc[joined.loc[valid, 'index'], 'static_source_type'] = joined.loc[valid, 'static_source_type'].values

    # --- 10. Save Base Dataset ---
    print("Saving Base Dataset...")
    out_all = os.path.join(output_dir, f'fire_detections_classified_{year}_{tile}.parquet')
    out_veg = os.path.join(output_dir, f'vegetation_fires_{year}_{tile}.parquet')
    out_stat = os.path.join(output_dir, f'static_heat_sources_{year}_{tile}.parquet')
    
    fires_gdf.to_parquet(out_all, index=False)
    fires_gdf[fires_gdf['classification']=="vegetation_fire"].to_parquet(out_veg, index=False)
    fires_gdf[fires_gdf['classification']=="static_heat_source"].to_parquet(out_stat, index=False)

    # --- 14. AGRICULTURE-AWARE DATASET (CDL, Strict Mutual Exclusivity) ---
    print("\n--- Building Agriculture-Aware Dataset (USDA CDL) ---")
    
    # SETTING: Buffer in Degrees (approx 500m)
    ag_buffer_degrees = 0.005
    
    if cdl_crop_fraction is not None:
        agri_gdf = fires_gdf_all.copy()
        
        # 1. Create Agriculture Mask (≥ threshold)
        print(f"  Creating agriculture mask (≥{agriculture_threshold_percent}% crop fraction)...")
        raw_agri_mask = (cdl_crop_fraction >= agriculture_threshold_percent)
        
        # 2. Apply Buffer (Dilation)
        ag_buffer_px = int(round(ag_buffer_degrees / cell_size_degrees))
        
        if ag_buffer_px > 0:
            struct = make_circular_struct(ag_buffer_px)
            agri_mask_buffered = ndi.binary_dilation(raw_agri_mask, structure=struct)
        else:
            agri_mask_buffered = raw_agri_mask

        # 3. Sample Masks at Fire Locations
        agri_gdf['pixel_col'] = ((agri_gdf.geometry.x - minx) / cell_size_degrees).astype(int).clip(0, width - 1)
        agri_gdf['pixel_row'] = ((maxy - agri_gdf.geometry.y) / cell_size_degrees).astype(int).clip(0, height - 1)
        
        rows_ag = agri_gdf['pixel_row'].to_numpy()
        cols_ag = agri_gdf['pixel_col'].to_numpy()

        in_static = (buffered_statics[rows_ag, cols_ag] == 1) | (built_up_raster[rows_ag, cols_ag] == 1)
        in_mtbs = (mtbs_raster[rows_ag, cols_ag] == 1)
        agri_flag = agri_mask_buffered[rows_ag, cols_ag]

        # 4. Filter & Classify (Strict Exclusion)
        in_any_ag = in_static | in_mtbs | agri_flag
        mask_count = in_static.astype(int) + in_mtbs.astype(int) + agri_flag.astype(int)
        overlap_mask = (mask_count > 1)
        keep_mask_ag = in_any_ag & (~overlap_mask)
        
        print(f"  Total candidates: {len(agri_gdf)}")
        print(f"  Excluded (overlap/conflicts): {(~keep_mask_ag).sum()}")
        
        agri_gdf = agri_gdf.loc[keep_mask_ag].copy()

        if not agri_gdf.empty:
            in_static = in_static[keep_mask_ag]
            in_mtbs = in_mtbs[keep_mask_ag]
            agri_flag = agri_flag[keep_mask_ag]

            # Classification
            classes = np.full(len(agri_gdf), "unknown", dtype=object)
            classes[in_mtbs] = "vegetation_fire"
            classes[in_static] = "static_heat_source"
            classes[agri_flag] = "agriculture_fire"
            agri_gdf['classification'] = classes

            # Metadata: CDL crop type + fraction at each fire location
            r_kept = rows_ag[keep_mask_ag]
            c_kept = cols_ag[keep_mask_ag]
            
            cdl_codes_at_fires = cdl_crop_category[r_kept, c_kept]
            agri_gdf['cdl_crop_code'] = cdl_codes_at_fires
            agri_gdf['cdl_crop_name'] = [
                CDL_CROP_NAMES.get(int(c), 'non-crop') for c in cdl_codes_at_fires
            ]
            agri_gdf['cdl_crop_fraction_pct'] = cdl_crop_fraction[r_kept, c_kept]
            
            # Save
            out_agri = os.path.join(output_dir, f'fire_detections_classified_agri_{year}_{tile}.parquet')
            agri_gdf.to_parquet(out_agri, index=False)
            print(f"  Saved Agri Dataset: {out_agri} (n={len(agri_gdf)})")
            print("  Agri Class Dist:", agri_gdf['classification'].value_counts().to_dict())
            
            # Print top crop types for ag fires
            ag_fires = agri_gdf[agri_gdf['classification'] == 'agriculture_fire']
            if not ag_fires.empty:
                print("\n  Top CDL crop types in agriculture fires:")
                top_crops = ag_fires['cdl_crop_name'].value_counts().head(10)
                for crop, count in top_crops.items():
                    print(f"    {crop}: {count:,} ({100*count/len(ag_fires):.1f}%)")
    else:
        print("No CDL data; skipping Agri dataset.")

# --------------------------
# Execution Block
# --------------------------

if __name__ == '__main__':
    # Configuration
    year = 2017
    tile_label = "CONUS"
    
    # INPUT: Single CSV File
    fire_detections_csv = str(path('yearly_viirs_dir') / f'viirs_detections_{year}.csv')

    static_sources_file = str(path('static_sources_csv'))
    additional_static_sources_file = str(path('additional_static_sources_csv'))
    mtbs_perims_file = str(path('mtbs_perimeters_shp'))
    output_dir = str(path('ml_data_dir'))

    # GHS Built-up Rasters (tile list lives in configs/paths.yaml)
    built_up_raster_files = [str(p) for p in paths('ghs_built_up_rasters')]

    # USDA Cropland Data Layer
    cdl_raster_file = str(path('cdl_raster'))

    print(f"\n=== Processing {year} ===")
    create_ml_ready_fire_dataset(
        fire_detections_csv=fire_detections_csv,
        static_sources_csv=static_sources_file,
        additional_static_sources_csv=additional_static_sources_file,
        built_up_raster_paths=built_up_raster_files,
        mtbs_perimeter_path=mtbs_perims_file,
        year=year,
        tile=tile_label,
        output_dir=output_dir,
        cell_size_degrees=0.005,
        built_up_threshold=20.0,
        built_up_assume_percentage=True,
        buffer_pixels=2,
        builtup_only_type_distance_threshold_m=1500.0,
        cdl_raster_path=cdl_raster_file,
        agriculture_threshold_percent=20.0
    )
    
    print("\nProcessing complete.")
