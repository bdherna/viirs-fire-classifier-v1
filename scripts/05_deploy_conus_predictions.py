# Source: 'VIIRS ML VALIDATION 8.19.26.ipynb', cell 19 ("TO DEPLOY ACROSS YEARS (12-feature model)").
# RECONSTRUCTED: the notebooks contain no deploy cell naming 10_features_grouped_stratified_FINAL.
# This is that cell with run_name changed to the FINAL run. Downstream scripts expect its output
# names: models/10_features_grouped_stratified_FINAL/predictions/predictions_CONUS_<year>_mean_cell.csv.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from viirs_fire_classifier_clean import ML_DATA_DIR, RasterCellFireModel

run_name = "10_features_grouped_stratified_FINAL"
model_dir = ML_DATA_DIR / "models" / run_name

model = RasterCellFireModel(year=2017)
model.load(model_dir)  # pulls in the 10 locked features + 'mean' aggregator from meta.json

pred_dir = model_dir / "predictions"
pred_dir.mkdir(parents=True, exist_ok=True)

for target_year in range(2017, 2026):
    print(f"\n{'='*60}")
    print(f"  Classifying CONUS {target_year}")
    print(f"{'='*60}")
    pred_path = pred_dir / f"predictions_CONUS_{target_year}_{model.cell_aggregator}_cell.csv"
    if pred_path.exists():
        print(f"  WARNING: Already exists, skipping: {pred_path.name}")
        continue
    model.classify_conus_year(
        target_year=target_year,
        output_path=pred_path
    )
    print(f"  OK: Saved -> {pred_path}")

print(f"\nDone! All predictions saved to {pred_dir}")
