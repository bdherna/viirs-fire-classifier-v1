# Source: 'LSA graphs and stuff (1).ipynb', cell 269
# Table 4 (mean annual 2018-2025, CONUS and three oil and gas regions).
# Extracted verbatim; only hardcoded local paths were replaced with configs/paths.yaml lookups.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config import path

"""
Table 4 -- Mean annual VIIRS C2.04 vs. Random Forest model classifications
(2018-2025) for CONUS, Permian Basin, Bakken Formation, and Eagle Ford Shale.

Values: mean annual detection counts and mean annual summed FRP (MW), with
percentages of row totals. VIIRS Static = Type 2 + Type 3 (offshore).
Rounding: nearest integer, ties rounded up (explicit; Python's round() and
numpy's round() use round-half-to-even, which would NOT round .5 up).

Runs the table twice:
  NEW Type -- the updated C2.04 Type (goes in the paper)
  OLD Type -- validation only; should reproduce the current Table 4
"""
import numpy as np
import pandas as pd
import geopandas as gpd
from pathlib import Path

# ============================== CONFIG ==============================
MERGED_PATH = path('outputs_dir') / 'new_type_outputs' / 'merged_new_type_predictions.csv.gz'
SAVE_DIR    = path('figures_dir')
SAVE_DIR.mkdir(parents=True, exist_ok=True)

YEARS = range(2018, 2026)
N_YEARS = len(YEARS)
C204_STATIC_TYPES = [2, 3]

REGIONS = [
    ("Permian Basin",    path('permian_basin_shp')),
    ("Bakken Formation", path('bakken_shp')),
    ("Eagle Ford Shale", path('eagle_ford_shp')),
]
# ====================================================================


def round_half_up(x, decimals=0):
    f = 10 ** decimals
    return np.floor(np.asarray(x, dtype=float) * f + 0.5) / f


def load_region(name, path):
    gdf = gpd.read_file(path).to_crs("EPSG:4326")
    if name == "Bakken Formation":   # same polygon choice as the regional figures
        area = gdf.to_crs("ESRI:102003").geometry.area / 1e6
        gdf = gdf[area > 1].copy()
        gdf = gdf.loc[[(gdf.to_crs("ESRI:102003").geometry.area).idxmax()]]
    return gdf[["geometry"]]


def summarize(sub, type_col, frp_col):
    """Mean annual totals for one region and one Type column (unrounded)."""
    t = sub[type_col]
    groups = {
        "VIIRS Veg":      t == 0,
        "VIIRS Static":   t.isin(C204_STATIC_TYPES),
        "Model Landscape": sub["pred3"] == "L",
        "Model Agri":      sub["pred3"] == "A",
        "Model Static":    sub["pred3"] == "S",
    }
    other = ~(groups["VIIRS Veg"] | groups["VIIRS Static"])
    if other.any():
        print(f"    [note] {other.sum():,} detections with Type not in 0/2/3 (excluded from VIIRS columns)")
    rows = {}
    rows["Det. Count"] = {k: m.sum() / N_YEARS for k, m in groups.items()}
    rows["FRP (MW)"]   = {k: sub.loc[m, frp_col].sum() / N_YEARS for k, m in groups.items()}
    for r in rows.values():
        r["Model Veg (L+A)"] = r["Model Landscape"] + r["Model Agri"]
        r["VIIRS Total"] = r["VIIRS Veg"] + r["VIIRS Static"]
        r["Model Total"] = r["Model Landscape"] + r["Model Agri"] + r["Model Static"]
    return rows


def build_table(region_data, type_col, frp_col, label):
    out = []
    for region, sub in region_data.items():
        for metric, r in summarize(sub, type_col, frp_col).items():
            row = {"Type version": label, "Region": region, "Metric": metric}
            for col in ["VIIRS Veg", "VIIRS Static", "Model Landscape", "Model Agri",
                        "Model Veg (L+A)", "Model Static"]:
                total = r["VIIRS Total"] if col.startswith("VIIRS") else r["Model Total"]
                row[col] = r[col]
                row[col + " %"] = (r[col] / total * 100) if total else 0.0
            row["VIIRS Total"] = r["VIIRS Total"]
            row["Model Total"] = r["Model Total"]
            out.append(row)
    return pd.DataFrame(out)


def print_table(df):
    show = ["VIIRS Veg", "VIIRS Static", "Model Landscape", "Model Agri", "Model Veg (L+A)", "Model Static"]
    for _, r in df.iterrows():
        cells = [f"{c}: {int(round_half_up(r[c])):,} ({round_half_up(r[c + ' %'], 1):.1f}%)" for c in show]
        print(f"  {r['Region']:<17} {r['Metric']:<10} | " + " | ".join(cells))
        vsum = int(round_half_up(r["VIIRS Veg"]) + round_half_up(r["VIIRS Static"]))
        msum = int(round_half_up(r["Model Landscape"]) + round_half_up(r["Model Agri"]) + round_half_up(r["Model Static"]))
        flag = "" if vsum == msum else "   <-- rounded row sums differ by rounding"
        print(f"  {'':<17} {'':<10} | rounded sums: VIIRS {vsum:,} / Model {msum:,}{flag}")


def main():
    print("Loading merged detections...")
    df = pd.read_csv(MERGED_PATH, usecols=lambda c: c in
                     {"lat", "lon", "year", "pred3", "type_new", "type_old", "frp", "frp_new"})
    df = df[df["year"].isin(list(YEARS))].copy()
    frp_col = "frp" if "frp" in df.columns else "frp_new"
    print(f"  {len(df):,} detections, {YEARS.start}-{YEARS.stop - 1}, FRP column: {frp_col}")

    pts = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326")
    region_data = {"CONUS": df}
    for name, path in REGIONS:
        poly = load_region(name, path)
        joined = gpd.sjoin(pts, poly, predicate="within")
        joined = joined[~joined.index.duplicated(keep="first")]
        region_data[name] = pd.DataFrame(joined.drop(columns=["geometry", "index_right"]))
        print(f"  {name}: {len(joined):,} detections")

    versions = [("NEW", "type_new")]
    if "type_old" in df.columns:
        versions.append(("OLD (validation)", "type_old"))

    tables = []
    for label, type_col in versions:
        print("\n" + "=" * 100)
        print(f"TABLE 4 -- MEAN ANNUAL ({YEARS.start}-{YEARS.stop - 1}), {label} C2.04 Type")
        print("=" * 100)
        t = build_table(region_data, type_col, frp_col, label)
        print_table(t)
        tables.append(t)

    out = pd.concat(tables, ignore_index=True)
    out_path = SAVE_DIR / "table4_mean_annual_regional.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved (unrounded values) -> {out_path}")


if __name__ == "__main__":
    main()
