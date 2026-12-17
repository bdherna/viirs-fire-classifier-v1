# Source: 'LSA graphs and stuff (1).ipynb', cell 256
# Extracted verbatim; only hardcoded local paths were replaced with configs/paths.yaml lookups.
#!/usr/bin/env python3
"""
Section 3.3 support script -- detection-level vs. cell-level (post-
aggregation) comparison for the final 10-feature model, test set.

Reproduces the structure of the original paper's aggregation-benefit
paragraph: overall accuracy before/after, per-class recall before/
after, and specific confusion-cell count changes (e.g. false
agriculture assignments on vegetation-dominated cells).
"""

import joblib
import pandas as pd
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from viirs_fire_classifier_clean import RasterCellFireModel, LABEL_TO_ID, CLASS_LABELS

FEATURES_10 = [
    'is_night', 'neighboring_detection_count_5year_prior', 'T5', 'MeanDT',
    'neighboring_cells_detection_count_prior_year', 'FRP',
    'neighboring_unique_years_detected_5year_prior', 'NormFRP',
    'unique_calendar_months_5year_prior', 'neighboring_unique_calendar_months_5year_prior',
]

RUN_NAME = "10_features_grouped_stratified_FINAL"

# Class order matching the paper's confusion matrix presentation
CLASS_ORDER = ['vegetation_fire', 'agriculture_fire', 'static_heat_source']
CLASS_DISPLAY = ['Landscape fire', 'Agricultural fire', 'Static heat source']


def build_grouped_stratified_split(X, y, full_df):
    groups = full_df['grid_cell_key']
    sgkf_outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    trainval_idx, test_idx = next(sgkf_outer.split(X, y, groups))
    return X.iloc[test_idx], y.iloc[test_idx], full_df.iloc[test_idx]


print("Loading 2017 data and rebuilding the split...")
model = RasterCellFireModel(year=2017)
X, y, full_df = model.prepare_training_data(feature_columns=FEATURES_10)
X_test, y_test, df_test = build_grouped_stratified_split(X, y, full_df)

model_dir = model.ml_data_dir / "models" / RUN_NAME
final_model = joblib.load(model_dir / 'fire_classifier_grid.pkl')
model.model = final_model
model.feature_columns = FEATURES_10
model.cell_aggregator = 'mean'

# --------------------------
# Detection-level predictions
# --------------------------
proba = final_model.predict_proba(X_test)
df_test_scored = df_test.copy()
df_test_scored['prob_static'] = proba[:, LABEL_TO_ID['static_heat_source']]
df_test_scored['prob_vegetation'] = proba[:, LABEL_TO_ID['vegetation_fire']]
df_test_scored['prob_agriculture'] = proba[:, LABEL_TO_ID['agriculture_fire']]

y_test_pred_det = final_model.predict(X_test)
id_to_label = {v: k for k, v in LABEL_TO_ID.items()}
y_test_str = y_test.map(id_to_label)
y_test_pred_str = pd.Series(y_test_pred_det, index=y_test.index).map(id_to_label)

# --------------------------
# Cell-level (post-aggregation) predictions
# --------------------------
cell_probs = model._aggregate_cell_probs(df_test_scored)
df_test_merged = df_test_scored.merge(cell_probs, on='grid_cell_key', how='left')

# --------------------------
# Overall accuracy + macro F1, before/after
# --------------------------
det_acc = accuracy_score(y_test_str, y_test_pred_str)
det_f1 = f1_score(y_test_str, y_test_pred_str, average='macro')
cell_acc = accuracy_score(df_test_merged['classification'], df_test_merged['cell_class'])
cell_f1 = f1_score(df_test_merged['classification'], df_test_merged['cell_class'], average='macro')

print("\n" + "=" * 80)
print("OVERALL: detection-level vs. cell-level (post-aggregation)")
print("=" * 80)
print(f"Accuracy: {det_acc:.4f} -> {cell_acc:.4f}")
print(f"Macro F1: {det_f1:.4f} -> {cell_f1:.4f}")

# --------------------------
# Per-class recall, before/after
# --------------------------
print("\nPer-class recall, detection-level vs. cell-level:")
det_report = classification_report(y_test_str, y_test_pred_str, labels=CLASS_ORDER,
                                     target_names=CLASS_DISPLAY, output_dict=True, digits=4)
cell_report = classification_report(df_test_merged['classification'], df_test_merged['cell_class'],
                                      labels=CLASS_ORDER, target_names=CLASS_DISPLAY, output_dict=True, digits=4)
for cls in CLASS_DISPLAY:
    print(f"  {cls}: {det_report[cls]['recall']:.4f} -> {cell_report[cls]['recall']:.4f} "
          f"(P: {det_report[cls]['precision']:.4f} -> {cell_report[cls]['precision']:.4f}, "
          f"F1: {det_report[cls]['f1-score']:.4f} -> {cell_report[cls]['f1-score']:.4f})")

# --------------------------
# Confusion matrices, raw counts
# --------------------------
cm_det = confusion_matrix(y_test_str, y_test_pred_str, labels=CLASS_ORDER)
cm_cell = confusion_matrix(df_test_merged['classification'], df_test_merged['cell_class'], labels=CLASS_ORDER)

print("\nDetection-level confusion matrix (rows=true, cols=pred, order=Landscape/Agriculture/Static):")
print(pd.DataFrame(cm_det, index=CLASS_DISPLAY, columns=CLASS_DISPLAY).to_string())

print("\nCell-level confusion matrix (rows=true, cols=pred, order=Landscape/Agriculture/Static):")
print(pd.DataFrame(cm_cell, index=CLASS_DISPLAY, columns=CLASS_DISPLAY).to_string())

print("\nKey confusion-cell changes (detection-level -> cell-level):")
labels_idx = {lbl: i for i, lbl in enumerate(CLASS_DISPLAY)}
pairs_of_interest = [
    ('Landscape fire', 'Agricultural fire', 'False agriculture assignments on vegetation-dominated cells'),
    ('Landscape fire', 'Static heat source', 'False static assignments on vegetation cells'),
    ('Agricultural fire', 'Landscape fire', 'Agriculture cells misclassified as landscape fire'),
]
for true_cls, pred_cls, desc in pairs_of_interest:
    i, j = labels_idx[true_cls], labels_idx[pred_cls]
    det_n, cell_n = cm_det[i, j], cm_cell[i, j]
    pct_change = (cell_n - det_n) / det_n * 100 if det_n else float('nan')
    print(f"  {desc}: {det_n:,} -> {cell_n:,} ({pct_change:+.0f}%)")

# Save everything
output_dir = model_dir / "diagnostics"
output_dir.mkdir(parents=True, exist_ok=True)
pd.DataFrame(cm_det, index=CLASS_DISPLAY, columns=CLASS_DISPLAY).to_csv(output_dir / "section33_cm_detection.csv")
pd.DataFrame(cm_cell, index=CLASS_DISPLAY, columns=CLASS_DISPLAY).to_csv(output_dir / "section33_cm_cell.csv")
print(f"\nSaved confusion matrices to: {output_dir}")
