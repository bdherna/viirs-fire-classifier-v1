# Source: 'LSA graphs and stuff (1).ipynb', cell 253
# Extracted verbatim; only hardcoded local paths were replaced with configs/paths.yaml lookups.
#!/usr/bin/env python3
"""
Aggregator comparison (mean vs. median vs. majority) for the FINAL
10-feature model, on the grouped+stratified split's validation set.

Same trained model, same detection-level predictions — only the
cell-level aggregation method changes. Test is not touched.
"""

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from viirs_fire_classifier_clean import RasterCellFireModel, LABEL_TO_ID

FEATURES_10 = [
    'is_night',
    'neighboring_detection_count_5year_prior',
    'T5',
    'MeanDT',
    'neighboring_cells_detection_count_prior_year',
    'FRP',
    'neighboring_unique_years_detected_5year_prior',
    'NormFRP',
    'unique_calendar_months_5year_prior',
    'neighboring_unique_calendar_months_5year_prior',
]

RUN_NAME = "10_features_grouped_stratified_FINAL"


def build_grouped_stratified_split(X, y, full_df):
    groups = full_df['grid_cell_key']
    sgkf_outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    trainval_idx, test_idx = next(sgkf_outer.split(X, y, groups))
    X_trainval, y_trainval = X.iloc[trainval_idx], y.iloc[trainval_idx]
    df_trainval = full_df.iloc[trainval_idx]
    groups_trainval = groups.iloc[trainval_idx]

    sgkf_inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    train_idx, val_idx = next(sgkf_inner.split(X_trainval, y_trainval, groups_trainval))
    X_val = X_trainval.iloc[val_idx]
    y_val = y_trainval.iloc[val_idx]
    df_val = df_trainval.iloc[val_idx]
    return X_val, y_val, df_val


print("Loading 2017 data and rebuilding the split...")
model = RasterCellFireModel(year=2017)
X, y, full_df = model.prepare_training_data(feature_columns=FEATURES_10)
X_val, y_val, df_val = build_grouped_stratified_split(X, y, full_df)

model_dir = model.ml_data_dir / "models" / RUN_NAME
final_model = joblib.load(model_dir / 'fire_classifier_grid.pkl')
model.model = final_model
model.feature_columns = FEATURES_10

# Detection-level probabilities computed ONCE — identical for every aggregator
proba = final_model.predict_proba(X_val)
df_val_scored = df_val.copy()
df_val_scored['prob_static'] = proba[:, LABEL_TO_ID['static_heat_source']]
df_val_scored['prob_vegetation'] = proba[:, LABEL_TO_ID['vegetation_fire']]
df_val_scored['prob_agriculture'] = proba[:, LABEL_TO_ID['agriculture_fire']]

results = []
for aggregator in ['mean', 'median', 'majority']:
    model.cell_aggregator = aggregator
    cell_probs = model._aggregate_cell_probs(df_val_scored)
    df_merged = df_val_scored.merge(cell_probs, on='grid_cell_key', how='left')

    macro_f1 = f1_score(df_merged['classification'], df_merged['cell_class'], average='macro')
    acc = accuracy_score(df_merged['classification'], df_merged['cell_class'])
    results.append({'aggregator': aggregator, 'val_macro_f1': round(macro_f1, 4), 'val_accuracy': round(acc, 4)})
    print(f"   - {aggregator.upper()}: Val Macro F1 = {macro_f1:.4f} | Accuracy = {acc:.4f}")

results_df = pd.DataFrame(results).sort_values('val_macro_f1', ascending=False)
print("\n" + "=" * 60)
print(results_df.to_string(index=False))

output_dir = model.ml_data_dir / "models" / RUN_NAME
out_path = output_dir / "aggregator_comparison_final.csv"
results_df.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")
