# Source: 'LSA graphs and stuff (1).ipynb', cell 265
# Extracted verbatim; only hardcoded local paths were replaced with configs/paths.yaml lookups.
"""
Recompute VIIRS C2.04 Type vs. Random Forest comparison numbers using the NEW
VNP14IMGML monthly files (only the Type field changed; detections are the same).

Steps
  1. Read the new monthly CSVs for each year, clip to CONUS.
  2. Join the new Type onto the existing model prediction CSVs (lat/lon/date[/time]).
  3. Report match rate, Type counts, Type x model crosstab, headline numbers
     used in Section 3.3, per-year/biennial VIIRS totals, and static FRP inflow/outflow.
  4. Save a merged per-year file so the figure scripts can reuse it.

Set paths in configs/paths.yaml, then run:  python scripts/10_viirs_type_comparison.py
"""
from pathlib import Path
import glob
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import path

# ============================== CONFIG ==============================
NEW_DIR  = path('viirs_c2_monthly_dir')
PRED_DIR = path('ml_data_dir') / 'models' / '10_features_grouped_stratified_FINAL' / 'predictions'
OUT_DIR  = path('outputs_dir') / 'new_type_outputs'
YEARS    = range(2017, 2026)
CONUS    = dict(lat_min=24.0, lat_max=50.0, lon_min=-125.0, lon_max=-66.0)
PRED_GLOB = "predictions_CONUS_{year}*.csv"     # adjust if your file names differ
ROUND = 4                                       # decimals used for lat/lon join keys
# ====================================================================


def norm(cols):
    return {c: c.strip().lower() for c in cols}


def pick(df, candidates, required=True, label=""):
    lower = {c.strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    if required:
        raise KeyError(f"Could not find {label} column. Tried {candidates}. "
                       f"Columns present: {list(df.columns)}")
    return None


def read_new_year(year):
    files = sorted(NEW_DIR.glob(f"VNP14IMGML.{year}??.C2.04.csv*"))
    if not files:
        raise FileNotFoundError(f"No monthly files for {year} in {NEW_DIR}")
    parts = []
    for f in files:
        df = pd.read_csv(f, skipinitialspace=True, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        lat = pick(df, ["lat", "latitude"], label="lat")
        lon = pick(df, ["lon", "long", "longitude"], label="lon")
        dt  = pick(df, ["yyyymmdd", "date", "acq_date"], label="date")
        tm  = pick(df, ["hhmm", "time", "acq_time"], required=False)
        ty  = pick(df, ["type"], label="type")
        fr  = pick(df, ["frp"], required=False)
        keep = {lat: "lat", lon: "lon", dt: "date_raw", ty: "type_new"}
        if tm: keep[tm] = "time_raw"
        if fr: keep[fr] = "frp_new"
        df = df[list(keep)].rename(columns=keep)
        df = df[(df.lat.between(CONUS["lat_min"], CONUS["lat_max"])) &
                (df.lon.between(CONUS["lon_min"], CONUS["lon_max"]))]
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out["date"] = pd.to_datetime(out["date_raw"].astype(str).str[:8], format="%Y%m%d", errors="coerce")
    return out


def read_pred_year(year):
    files = sorted(PRED_DIR.glob(PRED_GLOB.format(year=year)))
    if not files:
        raise FileNotFoundError(f"No prediction file for {year} in {PRED_DIR} ({PRED_GLOB})")
    df = pd.read_csv(files[0], low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    return df


def to_three_class(s):
    s = s.astype(str).str.lower()
    out = pd.Series("L", index=s.index)
    out[s.str.contains("agri")] = "A"
    out[s.str.contains("static")] = "S"
    return out


def build_year(year):
    new = read_new_year(year)
    pred = read_pred_year(year)

    lat = pick(pred, ["lat", "latitude"], label="pred lat")
    lon = pick(pred, ["lon", "longitude"], label="pred lon")
    dt  = pick(pred, ["date", "acq_date", "yyyymmdd"], label="pred date")
    tm  = pick(pred, ["hhmm", "time", "acq_time"], required=False)
    cl  = pick(pred, ["predicted_class", "prediction", "pred_class", "pred", "class",
                      "classification", "final_class", "cell_class"], label="pred class")
    fr  = pick(pred, ["frp"], required=False)
    old = pick(pred, ["type", "viirs_type"], required=False)

    p = pd.DataFrame({
        "lat": pred[lat], "lon": pred[lon],
        "date": pd.to_datetime(pred[dt], errors="coerce").dt.normalize(),
        "pred3": to_three_class(pred[cl]),
    })
    if fr:  p["frp"] = pred[fr]
    if old: p["type_old"] = pred[old]
    if tm:  p["time_raw"] = pred[tm].astype(str).str.zfill(4).str[-4:]

    p["klat"] = p.lat.round(ROUND); p["klon"] = p.lon.round(ROUND)
    new["klat"] = new.lat.round(ROUND); new["klon"] = new.lon.round(ROUND)
    keys = ["klat", "klon", "date"]
    if tm and "time_raw" in new:
        new["time_raw"] = new["time_raw"].astype(str).str.zfill(4).str[-4:]
        keys.append("time_raw")

    dup = new.duplicated(keys, keep=False).sum()
    new_u = new.drop_duplicates(keys, keep="first")[keys + ["type_new"] + (["frp_new"] if "frp_new" in new else [])]
    m = p.merge(new_u, on=keys, how="left")
    m["year"] = year
    matched = m.type_new.notna().mean() * 100
    print(f"  {year}: pred rows={len(p):,}  matched={matched:.3f}%  "
          f"new-file duplicate-key rows={dup:,}  join keys={keys}")
    return m


def pct(a, b):
    return 100 * a / b if b else float("nan")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Joining new Type onto model predictions...")
    frames = [build_year(y) for y in YEARS]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT_DIR / "merged_new_type_predictions.csv.gz", index=False)

    unmatched = df.type_new.isna().sum()
    print(f"\nTotal rows: {len(df):,}   unmatched (no new Type): {unmatched:,} "
          f"({pct(unmatched, len(df)):.3f}%)")
    df = df.dropna(subset=["type_new"]).copy()
    df["type_new"] = df.type_new.astype(int)
    N = len(df)

    # ---------------- Type counts ----------------
    print("\n" + "=" * 70 + "\nNEW VIIRS C2.04 TYPE COUNTS\n" + "=" * 70)
    tc = df.type_new.value_counts().sort_index()
    for t, n in tc.items():
        print(f"  Type {t}: {n:>10,}  ({pct(n, N):.2f}%)")
    n_veg = (df.type_new == 0).sum()
    n_static = df.type_new.isin([2, 3]).sum()
    print(f"  Vegetation (Type 0): {n_veg:,} ({pct(n_veg, N):.1f}%)")
    print(f"  Static (Type 2+3):   {n_static:,} ({pct(n_static, N):.1f}%)")

    # ---------------- Model totals ----------------
    mc = df.pred3.value_counts()
    m_static = mc.get("S", 0)
    m_veg = mc.get("L", 0) + mc.get("A", 0)
    print(f"\nModel: L={mc.get('L',0):,}  A={mc.get('A',0):,}  S={m_static:,}  "
          f"(veg {pct(m_veg, N):.1f}% / static {pct(m_static, N):.1f}%)")
    print(f"Static ratio model / VIIRS: {m_static / n_static:.2f}-fold   "
          f"net increase: {m_static - n_static:,}")

    # ---------------- Crosstab ----------------
    print("\n" + "=" * 70 + "\nTYPE (rows) x MODEL CLASS (cols)\n" + "=" * 70)
    ct = pd.crosstab(df.type_new, df.pred3).reindex(columns=["L", "A", "S"], fill_value=0)
    print(ct.to_string())
    print("\nRow percentages:")
    print((ct.div(ct.sum(axis=1), axis=0) * 100).round(1).to_string())

    t0 = df[df.type_new == 0].pred3.value_counts()
    print(f"\nType 0 reclassified: static {t0.get('S',0):,} ({pct(t0.get('S',0), n_veg):.1f}%), "
          f"agri {t0.get('A',0):,} ({pct(t0.get('A',0), n_veg):.1f}%), "
          f"landscape retained {t0.get('L',0):,} ({pct(t0.get('L',0), n_veg):.1f}%)")
    st = df[df.type_new.isin([2, 3])].pred3.value_counts()
    print(f"Static (2+3) -> model: static {pct(st.get('S',0), n_static):.1f}%, "
          f"agri {pct(st.get('A',0), n_static):.1f}%, landscape {pct(st.get('L',0), n_static):.1f}%")
    if (df.type_new == 3).any():
        t3 = df[df.type_new == 3].pred3
        print(f"Type 3 -> model static: {pct((t3 == 'S').sum(), len(t3)):.1f}%  (n={len(t3):,})")
    if (df.type_new == 2).any():
        t2 = df[df.type_new == 2].pred3
        print(f"Type 2 -> model static: {pct((t2 == 'S').sum(), len(t2)):.1f}%  (n={len(t2):,})")

    # ---------------- 2-class agreement ----------------
    v_static = df.type_new.isin([2, 3])
    m_is_static = df.pred3 == "S"
    agree = (v_static == m_is_static).sum()
    print("\n" + "=" * 70 + "\n2-CLASS AGREEMENT\n" + "=" * 70)
    print(f"  Overall agreement: {pct(agree, N):.1f}%")
    print(f"  VIIRS veg -> model static: {pct((~v_static & m_is_static).sum(), N):.1f}% of all detections")
    print(f"  VIIRS static -> model veg: {pct((v_static & ~m_is_static).sum(), N):.1f}% of all detections")

    # ---------------- Per-year / biennial ----------------
    print("\n" + "=" * 70 + "\nVIIRS TOTALS BY YEAR (new Type)\n" + "=" * 70)
    yr = df.assign(viirs2=np.where(v_static, "static", "veg")) \
           .groupby(["year", "viirs2"]).size().unstack(fill_value=0)
    yr["model_static"] = df[m_is_static].groupby("year").size()
    yr["model_veg"] = df[~m_is_static].groupby("year").size()
    print(yr.to_string())
    yr.to_csv(OUT_DIR / "viirs_vs_model_by_year.csv")

    # ---------------- FRP inflow / outflow ----------------
    frp_col = "frp" if "frp" in df else ("frp_new" if "frp_new" in df else None)
    if frp_col:
        print("\n" + "=" * 70 + "\nSTATIC-CLASS FRP RECONCILIATION (MW, all years)\n" + "=" * 70)
        f = df[frp_col]
        viirs_static_frp = f[v_static].sum()
        model_static_frp = f[m_is_static].sum()
        inflow = f[(~v_static) & m_is_static].sum()
        outflow = f[v_static & (~m_is_static)].sum()
        print(f"  VIIRS static FRP:  {viirs_static_frp:,.0f}")
        print(f"  Model static FRP:  {model_static_frp:,.0f}")
        print(f"  Net change:        {model_static_frp - viirs_static_frp:,.0f}")
        print(f"  Gross inflow:      {inflow:,.0f}")
        print(f"  Gross outflow:     {outflow:,.0f}")
        print(f"  Check inflow - outflow - net = {inflow - outflow - (model_static_frp - viirs_static_frp):.3f}")

    # ---------------- Old vs new Type (if old column existed) ----------------
    if "type_old" in df:
        print("\n" + "=" * 70 + "\nOLD TYPE (rows) vs NEW TYPE (cols): what changed\n" + "=" * 70)
        print(pd.crosstab(df.type_old, df.type_new).to_string())

    print(f"\nMerged file saved: {OUT_DIR / 'merged_new_type_predictions.csv.gz'}")


if __name__ == "__main__":
    main()
