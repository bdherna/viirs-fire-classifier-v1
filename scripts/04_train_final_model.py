# Source: 'VIIRS ML VALIDATION 8.19.26.ipynb', cell 31
# Changes from the notebook: local paths moved to configs/paths.yaml; some comments and console messages reworded (no logic changes).
#!/usr/bin/env python3
"""
FINAL test evaluation — 10-feature model, grouped+stratified split,
tuned hyperparameters (max_depth=15, min_samples_leaf=12, min_samples_split=4).

This is the only script that scores the test set. It trains on the same
training split, reports validation scores (to check the validation-test
gap), scores test once, and saves the trained model and its metadata.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from viirs_fire_classifier_clean import RasterCellFireModel, LABEL_TO_ID, CLASS_LABELS

FEATURES_10_REGROUPED = [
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

RF_PARAMS = dict(
    n_estimators=500,
    max_depth=15,
    min_samples_split=4,
    min_samples_leaf=12,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1,
)

RUN_NAME = "10_features_grouped_stratified_FINAL"


def build_grouped_stratified_split(X, y, full_df):
    groups = full_df['grid_cell_key']

    sgkf_outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    trainval_idx, test_idx = next(sgkf_outer.split(X, y, groups))

    X_trainval, X_test = X.iloc[trainval_idx], X.iloc[test_idx]
    y_trainval, y_test = y.iloc[trainval_idx], y.iloc[test_idx]
    df_trainval, df_test = full_df.iloc[trainval_idx], full_df.iloc[test_idx]
    groups_trainval = groups.iloc[trainval_idx]

    sgkf_inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    train_idx, val_idx = next(sgkf_inner.split(X_trainval, y_trainval, groups_trainval))

    X_train, X_val = X_trainval.iloc[train_idx], X_trainval.iloc[val_idx]
    y_train, y_val = y_trainval.iloc[train_idx], y_trainval.iloc[val_idx]
    df_train, df_val = df_trainval.iloc[train_idx], df_trainval.iloc[val_idx]

    return X_train, X_val, X_test, y_train, y_val, y_test, df_train, df_val, df_test


def score_split(name, rf, model, X_split, y_split, df_split):
    proba = rf.predict_proba(X_split)
    df_scored = df_split.copy()
    df_scored['prob_static'] = proba[:, LABEL_TO_ID['static_heat_source']]
    df_scored['prob_vegetation'] = proba[:, LABEL_TO_ID['vegetation_fire']]
    df_scored['prob_agriculture'] = proba[:, LABEL_TO_ID['agriculture_fire']]

    cell_probs = model._aggregate_cell_probs(df_scored)
    df_merged = df_scored.merge(cell_probs, on='grid_cell_key', how='left')

    y_pred = rf.predict(X_split)
    scores = {
        'det_f1_macro': float(f1_score(y_split, y_pred, average='macro')),
        'det_accuracy': float(accuracy_score(y_split, y_pred)),
        'cell_f1_macro': float(f1_score(df_merged['classification'], df_merged['cell_class'], average='macro')),
        'cell_accuracy': float(accuracy_score(df_merged['classification'], df_merged['cell_class'])),
    }
    print(f"   - {name}: Det F1={scores['det_f1_macro']:.4f} Acc={scores['det_accuracy']:.4f} "
          f"| Cell F1={scores['cell_f1_macro']:.4f} Acc={scores['cell_accuracy']:.4f}")
    return scores, df_merged


# --------------------------
# Load + split + train
# --------------------------
print("Loading 2017 data and rebuilding the grouped+stratified split...")
model = RasterCellFireModel(year=2017, cell_aggregator='mean')
X, y, full_df = model.prepare_training_data(feature_columns=FEATURES_10_REGROUPED)

X_train, X_val, X_test, y_train, y_val, y_test, df_train, df_val, df_test = \
    build_grouped_stratified_split(X, y, full_df)

print(f"Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")
print(f"\nTraining final model: {RF_PARAMS}")

final_model = RandomForestClassifier(**RF_PARAMS)
final_model.fit(X_train, y_train)
model.model = final_model
model.feature_columns = FEATURES_10_REGROUPED

# --------------------------
# Score train / val / test (test touched exactly once, here)
# --------------------------
print("\nFinal scores (Macro F1 + Accuracy):")
train_scores, _ = score_split("Train", final_model, model, X_train, y_train, df_train)
val_scores, df_val_merged = score_split("Val", final_model, model, X_val, y_val, df_val)
test_scores, df_test_merged = score_split("Test (touched once)", final_model, model, X_test, y_test, df_test)

print(f"\n   Train-Val gap (cell F1): {train_scores['cell_f1_macro'] - val_scores['cell_f1_macro']:.4f}")
print(f"   Val-Test gap  (cell F1): {val_scores['cell_f1_macro'] - test_scores['cell_f1_macro']:.4f}  "
      f"(should be small — confirms val wasn't overfit to)")

# --------------------------
# Per-class breakdown, val + test (labels=CLASS_LABELS)
# --------------------------
print("\nPer-class VALIDATION breakdown (cell-level):")
val_report_str = classification_report(
    df_val_merged['classification'], df_val_merged['cell_class'],
    labels=CLASS_LABELS, target_names=CLASS_LABELS, digits=4,
)
print(val_report_str)

print("Per-class TEST breakdown (cell-level):")
test_report_str = classification_report(
    df_test_merged['classification'], df_test_merged['cell_class'],
    labels=CLASS_LABELS, target_names=CLASS_LABELS, digits=4,
)
print(test_report_str)

# --------------------------
# Save everything
# --------------------------
output_dir = model.ml_data_dir / "models" / RUN_NAME
output_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(final_model, output_dir / 'fire_classifier_grid.pkl')
with open(output_dir / 'feature_columns.txt', 'w') as f:
    f.write('\n'.join(FEATURES_10_REGROUPED))
with open(output_dir / 'classification_reports.txt', 'w') as f:
    f.write("VALIDATION\n")
    f.write(val_report_str)
    f.write("\n\nTEST\n")
    f.write(test_report_str)

meta = {
    'year': 2017,
    'run_name': RUN_NAME,
    'split_method': 'StratifiedGroupKFold (grouped by grid_cell_key)',
    'feature_columns': FEATURES_10_REGROUPED,
    'num_features': len(FEATURES_10_REGROUPED),
    'rf_params': RF_PARAMS,
    'cell_aggregator': 'mean',
    'train_samples': len(X_train),
    'val_samples': len(X_val),
    'test_samples': len(X_test),
    'train_scores': train_scores,
    'val_scores': val_scores,
    'test_scores': test_scores,
}
with open(output_dir / 'meta.json', 'w') as f:
    json.dump(meta, f, indent=2)

print(f"\nSaved final model and diagnostics to: {output_dir}")
