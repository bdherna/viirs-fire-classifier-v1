# Source: 'VIIRS ML VALIDATION 8.19.26.ipynb', cell 27
# Changes from the notebook: local paths moved to configs/paths.yaml; some comments and console messages reworded (no logic changes).
#!/usr/bin/env python3
"""
STEP 2: Feature ranking and elimination sweep on the grouped and
stratified split.

The original 16-feature permutation importance ranking, and the 12-, 10-,
and 8-feature subsets chosen from it, were computed on a split stratified
by class only, so detections from the same grid cell could fall in both
training and validation. This script repeats the ranking and the
elimination sweep on a split grouped by grid cell and stratified by class,
so the ranking is not inflated by the model recognizing locations it has
already seen.

Hyperparameters are fixed at min_samples_leaf=4 here. They are tuned for
the selected feature set in step 3.

Output:
  - Validation importance (Gini, and permutation importance by macro F1
    and accuracy) for the full 16-feature model.
  - Feature elimination sweep (16 -> 4) using this ranking, on the same
    grouped and stratified split throughout.
"""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from viirs_fire_classifier_clean import RasterCellFireModel, LABEL_TO_ID, DEFAULT_FEATURE_COLUMNS

RF_PARAMS = dict(
    n_estimators=500,
    max_depth=30,
    min_samples_split=4,
    min_samples_leaf=4,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1,
)

RUN_NAME = "16_features_grouped_stratified_reranking"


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


def verify_zero_leakage(df_train, df_val, df_test):
    train_cells = set(df_train['grid_cell_key'])
    val_cells = set(df_val['grid_cell_key'])
    test_cells = set(df_test['grid_cell_key'])
    leaked = (train_cells & val_cells) | (train_cells & test_cells) | (val_cells & test_cells)
    if leaked:
        print(f"WARNING: {len(leaked)} grid cells appear in more than one split.")
    else:
        print("No grid cell appears in more than one split.")


# ============================================================
# PART 1 — Permutation importance on the full 16-feature model
# ============================================================
print("=" * 80)
print("PART 1: Permutation importance (16 features, grouped+stratified split)")
print("=" * 80)

model = RasterCellFireModel(year=2017, cell_aggregator='mean')
X, y, full_df = model.prepare_training_data(feature_columns=DEFAULT_FEATURE_COLUMNS)

X_train, X_val, X_test, y_train, y_val, y_test, df_train, df_val, df_test = \
    build_grouped_stratified_split(X, y, full_df)

print(f"Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")
verify_zero_leakage(df_train, df_val, df_test)

print("\nTraining full 16-feature model...")
rf_full = RandomForestClassifier(**RF_PARAMS)
rf_full.fit(X_train, y_train)

print("\nComputing permutation importance on validation set...")
gini_df = pd.DataFrame({
    'feature': DEFAULT_FEATURE_COLUMNS,
    'gini_importance': rf_full.feature_importances_,
})

perm_f1 = permutation_importance(
    rf_full, X_val, y_val, n_repeats=10, random_state=42, n_jobs=-1, scoring='f1_macro',
)
perm_acc = permutation_importance(
    rf_full, X_val, y_val, n_repeats=10, random_state=42, n_jobs=-1, scoring='accuracy',
)

combined = gini_df.copy()
combined['perm_f1_macro_mean'] = perm_f1.importances_mean
combined['perm_f1_macro_std'] = perm_f1.importances_std
combined['perm_accuracy_mean'] = perm_acc.importances_mean
combined['perm_accuracy_std'] = perm_acc.importances_std
combined = combined.sort_values('perm_f1_macro_mean', ascending=False)

output_dir = model.ml_data_dir / "models" / RUN_NAME
output_dir.mkdir(parents=True, exist_ok=True)
combined.to_csv(output_dir / "importance_combined_validation_grouped.csv", index=False)

print("\nNEW ranking (grouped+stratified, leak-free):")
print(combined[['feature', 'gini_importance', 'perm_f1_macro_mean', 'perm_accuracy_mean']].to_string(index=False))

old_ranking = [
    'is_night', 'neighboring_detection_count_5year_prior', 'T5', 'MeanDT',
    'neighboring_cells_detection_count_prior_year', 'FRP', 'detection_count_5year_prior',
    'neighboring_months_detected_5year_prior', 'neighboring_unique_years_detected_5year_prior',
    'NormFRP', 'unique_calendar_months_5year_prior', 'months_detected_5year_prior',
    'T4', 'detection_count_year_prior', 'neighboring_unique_calendar_months_5year_prior',
    'unique_years_detected_5year_prior',
]
new_ranking = combined['feature'].tolist()

print("\nRank changes vs. the old (leaky) permutation importance ranking:")
for feat in old_ranking:
    old_rank = old_ranking.index(feat) + 1
    new_rank = new_ranking.index(feat) + 1
    if abs(old_rank - new_rank) >= 2:
        arrow = "up " if new_rank < old_rank else "down "
        print(f"   {feat}: old #{old_rank} -> new #{new_rank} ({arrow}{abs(old_rank - new_rank)})")


# ============================================================
# PART 2 — Feature elimination sweep (16 -> 4) using the NEW ranking,
#          on the SAME grouped+stratified split throughout
# ============================================================
print("\n" + "=" * 80)
print("PART 2: Feature elimination sweep (grouped+stratified, new ranking)")
print("=" * 80)

results = []
for k in range(len(new_ranking), 3, -1):
    selected_features = new_ranking[:k]
    dropped_feature = new_ranking[k] if k < len(new_ranking) else "None (Full Set)"
    print(f"Testing top {k} features...")

    rf = RandomForestClassifier(**RF_PARAMS)
    rf.fit(X_train[selected_features], y_train)

    def cell_scores(X_split, y_split, df_split):
        proba = rf.predict_proba(X_split[selected_features])
        df_scored = df_split.copy()
        df_scored['prob_static'] = proba[:, LABEL_TO_ID['static_heat_source']]
        df_scored['prob_vegetation'] = proba[:, LABEL_TO_ID['vegetation_fire']]
        df_scored['prob_agriculture'] = proba[:, LABEL_TO_ID['agriculture_fire']]
        model.cell_aggregator = 'mean'
        cell_probs = model._aggregate_cell_probs(df_scored)
        df_merged = df_scored.merge(cell_probs, on='grid_cell_key', how='left')

        y_pred = rf.predict(X_split[selected_features])
        det_f1 = f1_score(y_split, y_pred, average='macro')
        det_acc = accuracy_score(y_split, y_pred)
        cell_f1 = f1_score(df_merged['classification'], df_merged['cell_class'], average='macro')
        cell_acc = accuracy_score(df_merged['classification'], df_merged['cell_class'])
        return det_f1, det_acc, cell_f1, cell_acc

    train_det_f1, train_det_acc, train_cell_f1, train_cell_acc = cell_scores(X_train, y_train, df_train)
    val_det_f1, val_det_acc, val_cell_f1, val_cell_acc = cell_scores(X_val, y_val, df_val)
    # The test set is not scored here; the feature count is chosen on validation.
    # Test is scored once, in step 4, for the chosen feature set.

    results.append({
        "num_features": k,
        "train_det_f1": round(train_det_f1, 4), "val_det_f1": round(val_det_f1, 4),
        "train_cell_f1": round(train_cell_f1, 4), "val_cell_f1": round(val_cell_f1, 4),
        "train_det_acc": round(train_det_acc, 4), "val_det_acc": round(val_det_acc, 4),
        "train_cell_acc": round(train_cell_acc, 4), "val_cell_acc": round(val_cell_acc, 4),
        "train_val_gap_cell_f1": round(train_cell_f1 - val_cell_f1, 4),
        "last_feature_included": selected_features[-1],
        "feature_removed_next": dropped_feature,
    })

results_df = pd.DataFrame(results)
print("\n" + "=" * 110)
print("Feature elimination sweep: grouped stratified split, train and validation only (test set not used)")
print("=" * 110)
print(results_df.to_string(index=False))

save_path = output_dir / "feature_elimination_sweep_grouped_stratified.csv"
results_df.to_csv(save_path, index=False)
print(f"\nSaved sweep results to: {save_path}")
print(f"Saved permutation importance to: {output_dir / 'importance_combined_validation_grouped.csv'}")

best_k_row = results_df.loc[results_df['val_cell_f1'].idxmax()]
print(f"\nBest k by val cell F1: {int(best_k_row['num_features'])} features "
      f"(val cell F1 = {best_k_row['val_cell_f1']:.4f})")
print("   The test set was not used. Choose k from the validation curve (look for a plateau),")
print("   then score the test set once for that configuration in a separate step.")
