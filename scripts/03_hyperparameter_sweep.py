# Source: 'VIIRS ML VALIDATION 8.19.26.ipynb', cell 28
# Changes from the notebook: local paths moved to configs/paths.yaml; some comments and console messages reworded (no logic changes).
#!/usr/bin/env python3
"""
STEP 3: Hyperparameter sweep for the 10-feature set on the grouped and
stratified split.

With grid cells kept within a single split, the train-validation gap
nearly doubled (0.05-0.07 -> 0.08-0.12), so min_samples_leaf=4, which was
tuned on the class-stratified split, is no longer a good choice. This
script sweeps a grid of RF hyperparameters on the same train/validation
split used in step 2 and scores validation only. The chosen configuration
is scored on test in step 4.
"""

from itertools import product

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from viirs_fire_classifier_clean import RasterCellFireModel, LABEL_TO_ID

# New locked 10-feature set (top-10 from the grouped+stratified re-ranking)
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

RUN_NAME = "10_features_grouped_stratified_hp_sweep"

# --------------------------
# Hyperparameter grid
# --------------------------
PARAM_GRID = {
    'max_depth': [15, 20, 25, 30],
    'min_samples_leaf': [4, 6, 8, 10, 12],
    'min_samples_split': [4, 8],
}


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

    # X_test/y_test/df_test intentionally returned but not used in this script
    return X_train, X_val, X_test, y_train, y_val, y_test, df_train, df_val, df_test


# --------------------------
# Load data + build split (same as the reranking script)
# --------------------------
print("Loading 2017 data...")
model = RasterCellFireModel(year=2017, cell_aggregator='mean')
X, y, full_df = model.prepare_training_data(feature_columns=FEATURES_10_REGROUPED)

X_train, X_val, X_test, y_train, y_val, y_test, df_train, df_val, df_test = \
    build_grouped_stratified_split(X, y, full_df)

print(f"Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,} (test untouched)")

# --------------------------
# Sweep
# --------------------------
combos = list(product(PARAM_GRID['max_depth'], PARAM_GRID['min_samples_leaf'], PARAM_GRID['min_samples_split']))
print(f"\nRunning {len(combos)} hyperparameter combinations (this will take a while)...\n")

results = []
for i, (max_depth, min_samples_leaf, min_samples_split) in enumerate(combos, 1):
    print(f"[{i}/{len(combos)}] max_depth={max_depth}, min_samples_leaf={min_samples_leaf}, "
          f"min_samples_split={min_samples_split}")

    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    def cell_scores(X_split, y_split, df_split):
        proba = rf.predict_proba(X_split)
        df_scored = df_split.copy()
        df_scored['prob_static'] = proba[:, LABEL_TO_ID['static_heat_source']]
        df_scored['prob_vegetation'] = proba[:, LABEL_TO_ID['vegetation_fire']]
        df_scored['prob_agriculture'] = proba[:, LABEL_TO_ID['agriculture_fire']]
        model.cell_aggregator = 'mean'
        cell_probs = model._aggregate_cell_probs(df_scored)
        df_merged = df_scored.merge(cell_probs, on='grid_cell_key', how='left')

        y_pred = rf.predict(X_split)
        det_f1 = f1_score(y_split, y_pred, average='macro')
        det_acc = accuracy_score(y_split, y_pred)
        cell_f1 = f1_score(df_merged['classification'], df_merged['cell_class'], average='macro')
        cell_acc = accuracy_score(df_merged['classification'], df_merged['cell_class'])
        return det_f1, det_acc, cell_f1, cell_acc

    train_det_f1, train_det_acc, train_cell_f1, train_cell_acc = cell_scores(X_train, y_train, df_train)
    val_det_f1, val_det_acc, val_cell_f1, val_cell_acc = cell_scores(X_val, y_val, df_val)
    # Test intentionally NOT scored here.

    results.append({
        'max_depth': max_depth,
        'min_samples_leaf': min_samples_leaf,
        'min_samples_split': min_samples_split,
        'train_det_f1': round(train_det_f1, 4),
        'val_det_f1': round(val_det_f1, 4),
        'train_cell_f1': round(train_cell_f1, 4),
        'val_cell_f1': round(val_cell_f1, 4),
        'train_det_acc': round(train_det_acc, 4),
        'val_det_acc': round(val_det_acc, 4),
        'train_cell_acc': round(train_cell_acc, 4),
        'val_cell_acc': round(val_cell_acc, 4),
        'overfit_gap_cell_f1': round(train_cell_f1 - val_cell_f1, 4),
    })

results_df = pd.DataFrame(results).sort_values('val_cell_f1', ascending=False)

print("\n" + "=" * 110)
print("Hyperparameter sweep: 10 features, grouped stratified split, validation only (sorted by val_cell_f1)")
print("=" * 110)
print(results_df.head(15).to_string(index=False))

output_dir = model.ml_data_dir / "models" / RUN_NAME
output_dir.mkdir(parents=True, exist_ok=True)
save_path = output_dir / "hp_sweep_grouped_stratified.csv"
results_df.to_csv(save_path, index=False)
print(f"\nSaved sweep results to: {save_path}")

best = results_df.iloc[0]
print(f"\nBest by val_cell_f1: max_depth={best['max_depth']}, "
      f"min_samples_leaf={best['min_samples_leaf']}, min_samples_split={best['min_samples_split']} "
      f"(val_cell_f1={best['val_cell_f1']:.4f}, gap={best['overfit_gap_cell_f1']:.4f})")

# Also flag the config with the smallest overfit gap among near-top performers,
# in case a slightly lower val score is worth trading for a meaningfully smaller gap.
near_top = results_df[results_df['val_cell_f1'] >= best['val_cell_f1'] - 0.005]
best_gap = near_top.sort_values('overfit_gap_cell_f1').iloc[0]
if best_gap.name != best.name:
    print(f"Smallest-gap config within 0.005 of best val score: "
          f"max_depth={best_gap['max_depth']}, min_samples_leaf={best_gap['min_samples_leaf']}, "
          f"min_samples_split={best_gap['min_samples_split']} "
          f"(val_cell_f1={best_gap['val_cell_f1']:.4f}, gap={best_gap['overfit_gap_cell_f1']:.4f})")

print("\nTest has NOT been touched. Score it exactly once for your final chosen config.")
