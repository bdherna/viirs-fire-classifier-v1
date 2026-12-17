# VIIRS Fire Classifier: `10_features_grouped_stratified_FINAL`

A random forest that labels each VIIRS active-fire detection over the contiguous US (CONUS) as one of three classes:

| Class | Label |
|---|---|
| `static_heat_source` | industrial, built-up, or other persistent non-fire heat sources |
| `vegetation_fire` | landscape (vegetation) fires |
| `agriculture_fire` | fires on cropland |

The model scores each detection. It then averages the class probabilities over each 0.01° grid cell and assigns every detection in the cell the cell's top class. The trained model is used to classify every CONUS detection from 2017 to 2025. A static-source mask is built from those predictions.

This repository contains the code that built, trained, validated, and deployed the final model. The code was extracted from the project's working notebooks. Each script's first line names the notebook and cell it came from.

---

## Pipeline

```
01 build labeled dataset (2017)
 |
02 rank 16 candidate features, elimination sweep -> choose top 10
 |
03 hyperparameter sweep (validation only)
 |
04 train FINAL model, score test once -> fire_classifier_grid.pkl, feature_columns.txt, meta.json, classification_reports.txt
 |
05 deploy: classify all CONUS detections, 2017-2025 -> predictions/predictions_CONUS_<year>_mean_cell.csv
 |
06 build static-source mask from predictions -> static_masks/*.shp
 |
07-10 validation
```

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/01_build_labeled_dataset.py` | Labels 2017 VIIRS detections with reference masks and writes `fire_detections_classified_agri_2017_CONUS.parquet`. |
| 2 | `scripts/02_feature_ranking_and_elimination.py` | Trains on all 16 candidate features. Ranks them by validation permutation importance (macro F1), then sweeps from the top 16 down to the top 4. |
| 3 | `scripts/03_hyperparameter_sweep.py` | Grid search over RF hyperparameters for the 10-feature set. Scores validation only. |
| 4 | `scripts/04_train_final_model.py` | Trains the final model. Reports train, validation, and test scores; test is scored once. Saves the model and metadata. |
| 5 | `scripts/05_deploy_conus_predictions.py` | Loads the final model and classifies all CONUS detections for each year from 2017 to 2025. **Reconstructed** (see [Notes](#notes-and-known-gaps)). |
| 6 | `scripts/06_build_static_mask.py` | Builds static-source mask polygons from the 2017–2025 predictions with buffers of 0, 0.005, and 0.01°. |
| 7 | `scripts/07_aggregator_comparison.py` | Compares mean, median, and majority-vote cell aggregation on the validation split. |
| 8 | `scripts/08_detection_vs_cell_test.py` | Compares detection-level and cell-level performance on the test split. |
| 9 | `scripts/09_static_mask_fn_analysis.py` | Counts how many true wildfire detections (MTBS/WFIGS, 2019–2022) each static mask would wrongly remove (false negatives). |
| 10 | `scripts/10_viirs_type_comparison.py` | Compares model classes with the VIIRS C2.04 `Type` field (VNP14IMGML monthly files). |

The shared model code (feature engineering, cell aggregation, training, and deployment) is in `src/viirs_fire_classifier_clean.py`. It is the standalone module the notebooks import.

Intermediate results from steps 2 and 3 are in `results/16_features_grouped_stratified_reranking/` and `results/10_features_grouped_stratified_hp_sweep/`. The FINAL run's `meta.json` (split sizes, hyperparameters, and train/validation/test scores) is in `results/10_features_grouped_stratified_FINAL/`.

### Manuscript figures and tables

Figure and table scripts are in `scripts/figures/` and `scripts/tables/`. Most read `merged_new_type_predictions.csv.gz`, which step 10 writes. That file joins the model predictions with the VIIRS C2.04 `Type` field.

| Item | Script | Notes |
|---|---|---|
| Figure 1 | _not included_ | Training-label datasets map. The plotting cell survives but the cell that loaded its data does not. |
| Figure 2 | `figures/fig02_ivanpah_site.py` | |
| Figure 3 | `figures/fig03_correlation_matrix.py` | Rebuilds the training matrix (needs the labeled 2017 parquet) |
| Figure 4 | `figures/fig04_feature_elimination.py` | Plots values from the step 2–4 outputs, typed into the script |
| Figure 5 | `figures/fig05_permutation_importance.py` | Plots the final model's validation permutation importances, typed into the script |
| Figure 6 | `figures/fig06_feature_distributions.py` | Rebuilds the training matrix (needs the labeled 2017 parquet) |
| Figure 7 | `figures/fig07_confusion_matrix.py` | Plots confusion-matrix counts from step 8, typed into the script |
| Figure 8 | `figures/fig08_conus_heatmaps.py` | |
| Figures 9, 11 | `figures/fig09_fig11_conus_and_regional_timeseries.py` | |
| Figure 10 | `figures/fig10_regional_static_maps.py` | |
| Figure 12 | `figures/fig12_conus_monthly_cycle.py` | Reads the step 5 prediction CSVs |
| Figure 13 | `figures/fig13_site_comparisons.py` | Also reads the 0.005° static mask |
| Table 2 | `02_feature_ranking_and_elimination.py` | `importance_combined_validation_grouped.csv` |
| Tables 3, 5 | `tables/table3_table5_annual_and_cumulative.py` | |
| Table 4 | `tables/table4_regional_mean_annual.py` | |
| Table 6 | `09_static_mask_fn_analysis.py` | |

---

## Training labels (`01_build_labeled_dataset.py`)

Training data uses 2017 detections only. Each detection is checked against three reference masks on a 0.005° grid:

- **Static:** static/industrial source points, rasterized and dilated by a circular 2-pixel buffer. A detection is also static if it falls on GHS built-up surface (GHS-BUILT-S E2018, R2023A) at 20% or more.
- **Vegetation:** MTBS burned-area perimeters with an ignition date (`Ig_Date`) in the target year.
- **Agriculture:** USDA Cropland Data Layer (2017). Cells with at least 20% crop fraction count, using crop codes 1–60 and 225–254. The mask is dilated by 0.005°.

A detection is kept only if it falls in **exactly one** of the three masks. Detections in more than one mask are dropped.

## Features (10)

From `scripts/04_train_final_model.py` (`FEATURES_10_REGROUPED`), with definitions from `compute_raster_cell_features` and `_standardize_detection_columns`. History features look back over the 5 years before the target year (year−5 to year−1). "Neighbor" features sum a value over the 8 surrounding 0.01° cells.

| Feature | Definition |
|---|---|
| `is_night` | Day/night flag (`DNFlag`): 1 = night |
| `T5` | VIIRS detection T5 brightness temperature |
| `MeanDT` | VIIRS detection `MeanDT` |
| `FRP` | Fire radiative power |
| `NormFRP` | `FRP / PixArea` (0 if `PixArea` ≤ 0) |
| `unique_calendar_months_5year_prior` | Number of distinct calendar months (1–12) with detections in this cell over the prior 5 years |
| `neighboring_detection_count_5year_prior` | Neighbors' total detections over the prior 5 years |
| `neighboring_cells_detection_count_prior_year` | Neighbors' total detections in the prior year |
| `neighboring_unique_years_detected_5year_prior` | Neighbors' summed count of distinct years with detections over the prior 5 years |
| `neighboring_unique_calendar_months_5year_prior` | Neighbors' summed count of distinct calendar months with detections over the prior 5 years |

These 10 are the top 10 of the 16 candidates (`DEFAULT_FEATURE_COLUMNS`) in step 2's ranking.

## Data split and model

- **Split:** grouped and stratified by `grid_cell_key`, so no grid cell appears in more than one split. An outer `StratifiedGroupKFold(n_splits=5)` holds out one fold as the test set. An inner `StratifiedGroupKFold(n_splits=4)` holds out one fold of the remainder for validation. This gives roughly 60/20/20, with `random_state=42` throughout.
- **Classifier:** `RandomForestClassifier(n_estimators=500, max_depth=15, min_samples_split=4, min_samples_leaf=12, class_weight='balanced', random_state=42)`.
- **Hyperparameter grid (step 3):** `max_depth` ∈ {15, 20, 25, 30}, `min_samples_leaf` ∈ {4, 6, 8, 10, 12}, `min_samples_split` ∈ {4, 8}.
- **Cell aggregation:** the mean of each class probability over a grid cell, then the highest-probability class (`cell_aggregator='mean'`).

## Results

The tables below are copied from [`results/10_features_grouped_stratified_FINAL/`](results/10_features_grouped_stratified_FINAL/), which holds the files written by the FINAL run. All are cell-level (after aggregation) scores over labeled detections.

**Test split** (`classification_reports.txt`):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| static_heat_source | 0.9327 | 0.9076 | 0.9200 | 12,587 |
| vegetation_fire | 0.9494 | 0.9516 | 0.9505 | 44,514 |
| agriculture_fire | 0.7985 | 0.8125 | 0.8054 | 13,635 |
| **Accuracy** | | | **0.9169** | 70,736 |
| **Macro avg** | 0.8936 | 0.8905 | 0.8920 | 70,736 |

**Validation split:** accuracy 0.9142, macro F1 0.8865 (n = 71,976).

**Aggregator comparison on validation** (`aggregator_comparison_final.csv`): mean 0.8865 macro F1, median 0.8863, majority 0.8853.

Other result files:
- `viirs_vs_model_by_year.csv`: per-year VIIRS (new `Type`) and model static/vegetation counts, 2017–2025.
- `fn_analysis_fixed_mask_2019_2022.csv`: static-mask false negatives against MTBS and WFIGS, 2019–2022.

---

## Setup

Requires Python 3.13 (the version the notebooks ran on).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp configs/paths.example.yaml configs/paths.yaml   # then edit paths
```

`scikit-learn` is pinned to **1.7.2**, the version that saved the model pickle.

### Data

No data is included in this repository. Point `configs/paths.yaml` at local copies of:

| Key | Contents |
|---|---|
| `yearly_viirs_dir` | `viirs_detections_<year>.csv`, CONUS VIIRS detections per year. Deploying 2017–2025 needs 2012–2025 because of the 5-year history window. |
| `static_sources_csv`, `additional_static_sources_csv` | Static and industrial source point lists |
| `mtbs_perimeters_shp` | MTBS burned-area perimeters (`mtbs_perims_DD.shp`) |
| `ghs_built_up_rasters` | GHS-BUILT-S E2018 R2023A tiles (the 11 tiles are listed in the example config) |
| `cdl_raster` | USDA Cropland Data Layer, 2017, 30 m |
| `wfigs_perimeters_shp` | WFIGS interagency fire perimeters (validation only) |
| `viirs_c2_monthly_dir` | `VNP14IMGML.<YYYYMM>.C2.04.csv` monthly files (script 10 only) |
| `ml_data_dir` | Working directory. Receives the labeled parquet and `models/<run>/...` |

### Model weights

`fire_classifier_grid.pkl` (~179 MB) is not stored in git. Download `10_features_grouped_stratified_FINAL_model.zip` from the repository's **v1.0 release**. Unzip it into `<ml_data_dir>/models/10_features_grouped_stratified_FINAL/`, or regenerate the model with steps 1 and 4.

`load()` reads `meta.json` if it is present and otherwise keeps the class default aggregator (`'median'`). Without `meta.json`, set `model.cell_aggregator = 'mean'` after loading to match the FINAL run.

## Usage

Run from the repository root:

```bash
python scripts/01_build_labeled_dataset.py
python scripts/02_feature_ranking_and_elimination.py   # optional: reproduces feature selection
python scripts/03_hyperparameter_sweep.py              # optional: reproduces tuning
python scripts/04_train_final_model.py
python scripts/05_deploy_conus_predictions.py
python scripts/06_build_static_mask.py
python scripts/07_aggregator_comparison.py
python scripts/08_detection_vs_cell_test.py
python scripts/09_static_mask_fn_analysis.py
python scripts/10_viirs_type_comparison.py
```

To classify one year with an existing model:

```python
import sys; sys.path.insert(0, "src")
from viirs_fire_classifier_clean import ML_DATA_DIR, RasterCellFireModel

model = RasterCellFireModel(year=2017)
model.load(ML_DATA_DIR / "models" / "10_features_grouped_stratified_FINAL")  # restores features and the 'mean' aggregator
df = model.classify_conus_year(2024, output_path="predictions_CONUS_2024_mean_cell.csv")
```

Output columns include `prob_static`, `prob_vegetation`, `prob_agriculture` (per detection), the cell-level probabilities, `pred_class`, and the one-hot flags `pred_is_static`, `pred_is_vegetation`, and `pred_is_agriculture`.

---

## Notes and known gaps

- Step 5 is reconstructed. None of the notebooks has a deploy cell that names `10_features_grouped_stratified_FINAL`. The script reuses a deploy cell (`VIIRS ML VALIDATION 8.19.26.ipynb`, cell 19) with only the run name changed. Its output names match what steps 6, 9, and 10 read.
- Step 6 ran one buffer setting at a time in the notebook. The script builds all three masks (0, 0.005, and 0.01°) because step 9 compares them.
- The model class defaults to `cell_aggregator='median'`. The FINAL run uses `'mean'`, stored in `meta.json` and restored by `load()`
- **Figure 1** has no script because the cell that loaded its data could not be recovered.
- The `__main__` block of `src/viirs_fire_classifier_clean.py` runs an older 16-feature, non-grouped experiment. It is not part of the 'final' pipeline.

## License

MIT. See [LICENSE](LICENSE).
