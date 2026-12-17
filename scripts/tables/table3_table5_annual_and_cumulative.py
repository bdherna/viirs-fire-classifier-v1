# Source: 'LSA graphs and stuff (1).ipynb', cell 271
# Tables 3 and 5 (annual counts; cumulative detections and FRP).
# Extracted verbatim; only hardcoded local paths were replaced with configs/paths.yaml lookups.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config import path

"""
Revision numbers for JR's comments, CONUS 2017-2025, NEW C2.04 Type.

  1. Table 3 (annual): VIIRS veg/static + model L / A / Veg(L+A) / S per year,
     counts and % of row total, with a 2017-2025 total row
  2. Table 5: cumulative detections and FRP by class (VIIRS new Type and model)
  3. FRP reconciliation: Type x model-class FRP crosstab; static inflow and
     outflow split by model class (fills the agri / landscape MW placeholders)
  4. Annual FRP by class + annual % change in static and veg FRP
     (the "58.3-92.6% / 0.9-4.6%" sentence and the 2025 sentence)

VIIRS Static = Type 2 + Type 3. Rounding: half up, same as the Table 4 script.
"""
import numpy as np
import pandas as pd
from pathlib import Path

# ============================== CONFIG ==============================
MERGED_PATH = path('outputs_dir') / 'new_type_outputs' / 'merged_new_type_predictions.csv.gz'
SAVE_DIR    = path('figures_dir')
SAVE_DIR.mkdir(parents=True, exist_ok=True)

YEARS = list(range(2017, 2026))
STATIC_TYPES = [2, 3]
# ====================================================================

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)


def rhu(x, decimals=0):
    f = 10 ** decimals
    return np.floor(np.asarray(x, dtype=float) * f + 0.5) / f


def header(title):
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)


def show(t):
    f = t.copy().astype(object)
    for c in t.columns:
        if str(c).endswith("%"):
            f[c] = [f"{rhu(x, 1):.1f}" for x in t[c]]
        else:
            f[c] = [f"{int(rhu(x)):,}" for x in t[c]]
    print(f.to_string())


def by_year(df, group_col, value_col, cols):
    t = df.pivot_table(index="year", columns=group_col, values=value_col,
                       aggfunc="sum", fill_value=0)
    t = t.reindex(index=YEARS, columns=cols, fill_value=0).astype(float)
    t.loc["Total"] = t.sum()
    return t


def annual_block(df, value_col):
    """Annual VIIRS vs model totals (counts if value_col='one', FRP otherwise)."""
    m = by_year(df, "pred3", value_col, ["L", "A", "S"])
    v = by_year(df, "viirs2", value_col, ["Veg", "Static"])
    vt = v["Veg"] + v["Static"]
    mt = m.sum(axis=1)
    out = pd.DataFrame(index=m.index)
    out["VIIRS Veg"] = v["Veg"]
    out["VIIRS Veg %"] = v["Veg"] / vt * 100
    out["VIIRS Static"] = v["Static"]
    out["VIIRS Static %"] = v["Static"] / vt * 100
    out["Model Landscape"] = m["L"]
    out["Model Landscape %"] = m["L"] / mt * 100
    out["Model Agri"] = m["A"]
    out["Model Agri %"] = m["A"] / mt * 100
    out["Model Veg (L+A)"] = m["L"] + m["A"]
    out["Model Veg (L+A) %"] = (m["L"] + m["A"]) / mt * 100
    out["Model Static"] = m["S"]
    out["Model Static %"] = m["S"] / mt * 100
    out["Total"] = mt
    out["Static change vs VIIRS %"] = (m["S"] - v["Static"]) / v["Static"] * 100
    out["Veg change vs VIIRS %"] = ((m["L"] + m["A"]) - v["Veg"]) / v["Veg"] * 100
    return out


def main():
    print("Loading merged detections...")
    df = pd.read_csv(MERGED_PATH, usecols=lambda c: c in
                     {"year", "pred3", "type_new", "frp", "frp_new"})
    frp_col = "frp" if "frp" in df.columns else "frp_new"
    df = df[df["year"].isin(YEARS)].copy()
    df["one"] = 1
    df["viirs2"] = np.where(df["type_new"].eq(0), "Veg",
                            np.where(df["type_new"].isin(STATIC_TYPES), "Static", "Other"))
    n_other = int((df["viirs2"] == "Other").sum())
    print(f"  {len(df):,} detections, {YEARS[0]}-{YEARS[-1]}, FRP column: {frp_col}")
    if n_other:
        print(f"  [note] {n_other:,} detections with Type not in 0/2/3 (excluded from VIIRS columns)")

    # ---------------- 1. Table 3: annual counts ----------------
    counts = annual_block(df, "one")
    header("1. TABLE 3 -- ANNUAL DETECTION COUNTS (% of row total), NEW Type")
    show(counts.drop(columns=["Static change vs VIIRS %", "Veg change vs VIIRS %"]))
    header("1b. Annual static / veg DETECTION change, model vs VIIRS (%)")
    show(counts[["Static change vs VIIRS %", "Veg change vs VIIRS %"]])

    # ---------------- 4. Annual FRP ----------------
    frp = annual_block(df, frp_col)
    header("4. ANNUAL FRP (MW) BY CLASS (% of row total), NEW Type")
    show(frp.drop(columns=["Static change vs VIIRS %", "Veg change vs VIIRS %"]))
    header("4b. Annual static / veg FRP change, model vs VIIRS (%)")
    show(frp[["Static change vs VIIRS %", "Veg change vs VIIRS %"]])
    yrs = [y for y in YEARS if y <= 2024]
    for label, ys in [("2017-2024", yrs), ("2017-2025", YEARS)]:
        s = frp.loc[ys, "Static change vs VIIRS %"]
        v = frp.loc[ys, "Veg change vs VIIRS %"]
        print(f"  {label}: static FRP change {rhu(s.min(), 1):.1f}% to {rhu(s.max(), 1):.1f}% | "
              f"veg FRP change {rhu(v.min(), 1):.1f}% to {rhu(v.max(), 1):.1f}%")
    print(f"  2025 alone: static {rhu(frp.loc[2025, 'Static change vs VIIRS %'], 1):.1f}% | "
          f"veg {rhu(frp.loc[2025, 'Veg change vs VIIRS %'], 1):.1f}%")
    print(f"  VIIRS static detections per year: {int(counts.loc[YEARS, 'VIIRS Static'].min()):,}"
          f" to {int(counts.loc[YEARS, 'VIIRS Static'].max()):,}")

    # ---------------- 2. Table 5: cumulative ----------------
    header("2. TABLE 5 -- CUMULATIVE 2017-2025 (detections and FRP, % of all)")
    n_all, f_all = len(df), df[frp_col].sum()
    rows = [
        ("VIIRS", "Vegetation fires (type 0)", df["viirs2"] == "Veg"),
        ("VIIRS", "Static heat sources (types 2 and 3)", df["viirs2"] == "Static"),
        ("Model", "Landscape fires", df["pred3"] == "L"),
        ("Model", "Agricultural fires", df["pred3"] == "A"),
        ("Model", "Vegetation fires (L+A)", df["pred3"].isin(["L", "A"])),
        ("Model", "Static heat sources", df["pred3"] == "S"),
    ]
    t5 = []
    for src, cls, m in rows:
        n, f = int(m.sum()), df.loc[m, frp_col].sum()
        t5.append({"Source": src, "Class": cls, "Detections": n,
                   "Detections %": n / n_all * 100, "FRP (MW)": f, "FRP %": f / f_all * 100})
    t5 = pd.DataFrame(t5).set_index(["Source", "Class"])
    show(t5)
    print(f"  All detections: {n_all:,} | All FRP: {int(rhu(f_all)):,} MW")

    # ---------------- 3. FRP reconciliation ----------------
    header("3. FRP (MW) CROSSTAB -- VIIRS Type (rows) x model class (cols)")
    xt = df.pivot_table(index="type_new", columns="pred3", values=frp_col,
                        aggfunc="sum", fill_value=0).reindex(columns=["L", "A", "S"], fill_value=0)
    show(xt)

    viirs_static_frp = df.loc[df["viirs2"] == "Static", frp_col].sum()
    viirs_veg_frp = df.loc[df["viirs2"] == "Veg", frp_col].sum()
    model_static_frp = df.loc[df["pred3"] == "S", frp_col].sum()
    inflow = df.loc[(df["viirs2"] == "Veg") & (df["pred3"] == "S"), frp_col].sum()
    out_a = df.loc[(df["viirs2"] == "Static") & (df["pred3"] == "A"), frp_col].sum()
    out_l = df.loc[(df["viirs2"] == "Static") & (df["pred3"] == "L"), frp_col].sum()
    net = model_static_frp - viirs_static_frp

    header("3b. STATIC FRP RECONCILIATION (MW)")
    print(f"  VIIRS static FRP:               {int(rhu(viirs_static_frp)):,}")
    print(f"  Model static FRP:               {int(rhu(model_static_frp)):,}")
    print(f"  Net change:                     {int(rhu(net)):,}  "
          f"({rhu(net / viirs_static_frp * 100, 1):.1f}% increase)")
    print(f"  Gross inflow (type 0 -> S):     {int(rhu(inflow)):,}")
    print(f"  Gross outflow (types 2+3 -> L/A): {int(rhu(out_a + out_l)):,}")
    print(f"    to agricultural:              {int(rhu(out_a)):,}")
    print(f"    to landscape:                 {int(rhu(out_l)):,}")
    print(f"  Net as % of VIIRS veg FRP:      {rhu(net / viirs_veg_frp * 100, 1):.1f}%")
    print(f"  Check inflow - outflow - net:   {inflow - out_a - out_l - net:.3f}")

    # ---------------- save ----------------
    counts.to_csv(SAVE_DIR / "revision_table3_annual_counts.csv")
    frp.to_csv(SAVE_DIR / "revision_annual_frp.csv")
    t5.to_csv(SAVE_DIR / "revision_table5_cumulative.csv")
    xt.to_csv(SAVE_DIR / "revision_frp_crosstab.csv")
    print(f"\nSaved unrounded CSVs -> {SAVE_DIR}")


if __name__ == "__main__":
    main()
