#!/usr/bin/env python3
# Source: viirs_fire_classifier_clean.py from the author's working folder (modified 2026-08-20), the module the notebooks import.
# Changes from the original: local paths moved to configs/paths.yaml; some comments and console messages reworded (no logic changes).
"""
CONUS-wide Geo-grid-cell fire classification (static vs vegetation vs agriculture)
with grid-cell engineered features.

- Training on labeled detections (3 classes: static_heat_source, vegetation_fire, agriculture_fire):
  ML_DATA_DIR/fire_detections_classified_agri_<year>_CONUS.parquet
(e.g., fire_detections_classified_agri_2017_CONUS.parquet)

- ALL grid-cell features are computed from the past 5 years (target_year-5 .. target_year-1),
using CONUS-wide yearly VIIRS CSVs:
  YEARLY_CONUS_DIR/viirs_detections_<year>.csv   (2012..2024)

- Grid cell identity: (lat_grid, lon_grid) at 0.01-degree precision.

Cell-level aggregation:
- cell_aggregator ∈ {'mean', 'median', 'majority'}
- mean/median: aggregate detection-level class probabilities per cell,
               then take argmax over classes.
- majority: majority vote on detection-level predicted class per cell.

Outputs:
- Model bundle (RandomForest), feature list, and meta in:
  ML_DATA_DIR/models/<run_name>/
- Predictions file per year for CONUS, written as CSV by
  scripts/05_deploy_conus_predictions.py:
  ML_DATA_DIR/models/<run_name>/predictions/predictions_CONUS_<year>_<aggregator>_cell.csv
  (classify_conus_year() writes CSV or parquet based on the output_path suffix;
  with no output_path it writes ML_DATA_DIR/predictions_CONUS_<year>_<aggregator>_cell.parquet)
Each row is a detection with:
  prob_static, prob_vegetation, prob_agriculture,
  cell-level aggregated probabilities, and pred_class.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

# --------------------------
# Config
# --------------------------
from config import path as _cfg_path

ML_DATA_DIR = _cfg_path('ml_data_dir')
VIIRS_TILES_DIR = _cfg_path('viirs_tiles_dir')
YEARLY_CONUS_DIR = _cfg_path('yearly_viirs_dir')

# --------------------------
# Class label mapping (3 classes)
# --------------------------
CLASS_LABELS = ['static_heat_source', 'vegetation_fire', 'agriculture_fire']
LABEL_TO_ID = {c: i for i, c in enumerate(CLASS_LABELS)}
ID_TO_LABEL = {i: c for c, i in LABEL_TO_ID.items()}

# Baseline 16-feature set (matches the original production run).
# Pass a subset via `feature_columns=` on train_eval_60_20_20() to run
# the 12- or 8-feature subsets without changing this default.
DEFAULT_FEATURE_COLUMNS = [
    # Grid-cell history
    'detection_count_year_prior', 'detection_count_5year_prior',
    'months_detected_5year_prior',
    'unique_calendar_months_5year_prior',
    'unique_years_detected_5year_prior',
    'neighboring_cells_detection_count_prior_year',
    'neighboring_months_detected_5year_prior',
    'neighboring_detection_count_5year_prior',
    'neighboring_unique_calendar_months_5year_prior',
    'neighboring_unique_years_detected_5year_prior',
    # Per-detection
    'FRP', 'MeanDT', 'T4', 'T5',
    'is_night',
    'NormFRP',
]


# --------------------------
# Helpers (datetime & grid-cell)
# --------------------------
def ensure_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """Build datetime from YYYYMMDD and HHMM or existing date column."""
    df = df.copy()
    if 'date' in df.columns and pd.api.types.is_datetime64_any_dtype(df['date']):
        return df

    if {'YYYYMMDD', 'HHMM'}.issubset(df.columns):
        hhmm = df['HHMM'].astype(str).str.zfill(4)
        dt_str = df['YYYYMMDD'].astype(str) + hhmm
        df['date'] = pd.to_datetime(dt_str, format='%Y%m%d%H%M', errors='coerce')
    else:
        df['date'] = pd.to_datetime(df.get('date', pd.NaT), errors='coerce')
    return df


def make_grid_cell_key(df: pd.DataFrame, precision: float = 0.01) -> pd.DataFrame:
    """
    Build a geographic cell key (e.g., '34.01|-117.55') based on a 0.01-degree grid.
    Adds 'lat_grid', 'lon_grid', and 'grid_cell_key' columns.
    """
    df = df.copy()

    if 'lat' not in df.columns and 'Lat' in df.columns:
        df = df.rename(columns={'Lat': 'lat'})
    if 'lon' not in df.columns and 'Lon' in df.columns:
        df = df.rename(columns={'Lon': 'lon'})
    if 'lat' not in df.columns and 'latitude' in df.columns:
        df = df.rename(columns={'latitude': 'lat'})
    if 'lon' not in df.columns and 'longitude' in df.columns:
        df = df.rename(columns={'longitude': 'lon'})

    missing = [k for k in ('lat', 'lon') if k not in df.columns]
    if missing:
        raise KeyError(f"Missing required lat/lon columns: {missing}")

    factor = 1.0 / precision
    df['lat_grid'] = np.floor(df['lat'] * factor) / factor
    df['lon_grid'] = np.floor(df['lon'] * factor) / factor

    df['grid_cell_key'] = (
        df[['lat_grid', 'lon_grid']]
        .round(5)
        .astype(str)
        .agg('|'.join, axis=1)
    )
    return df


def split_grid_cell_key(s: pd.Series) -> pd.DataFrame:
    """Split geographic cell key back into lat_grid, lon_grid."""
    parts = s.str.split('|', expand=True)
    parts.columns = ['lat_grid', 'lon_grid']
    parts['lat_grid'] = parts['lat_grid'].astype(float)
    parts['lon_grid'] = parts['lon_grid'].astype(float)
    return parts


def longest_consecutive_streak(dates_series: pd.Series) -> int:
    """Longest run of consecutive days in a date series."""
    if dates_series.empty:
        return 0
    days = (
        pd.to_datetime(dates_series)
        .dt.floor('D')
        .dropna()
        .drop_duplicates()
        .sort_values()
    )
    if len(days) <= 1:
        return int(len(days))
    diffs = days.diff().dt.days.fillna(0)
    max_streak, current = 1, 1
    for d in diffs.iloc[1:]:
        if d == 1:
            current += 1
            max_streak = max(max_streak, current)
        else:
            current = 1
    return int(max_streak)


def map_is_night(series: pd.Series) -> pd.Series:
    """
    Map DNFlag to night=1, day=0. Adjust if the input encoding differs.
    Accepts 'D'/'N', 'Day'/'Night', or boolean-like values.
    """
    s = series.astype(str).str.strip().str.lower()
    night_like = {'n', 'night', 'dn', 'true', 't', '1'}
    return s.isin(night_like).astype(int)


def neighbor_sum_for_grid_cells(base_cells_idx: pd.DataFrame,
                                 lookup_counts: pd.DataFrame,
                                 precision: float = 0.01) -> pd.DataFrame:
    """
    Compute sum of neighbor detection counts (prior year) for each base 0.01-degree grid cell.
    """
    base = base_cells_idx.copy()
    look = lookup_counts.copy()

    for c in ['lat_grid', 'lon_grid']:
        base[c] = base[c].round(5)
        look[c] = look[c].round(5)

    look = look.set_index(['lat_grid', 'lon_grid'])
    look_dict = {
        (float(k[0]), float(k[1])): int(v)
        for k, v in look['neighbor_count'].to_dict().items()
    }

    offsets = [
        (-precision, -precision), (-precision, 0), (-precision, precision),
        (0, -precision), (0, precision),
        (precision, -precision), (precision, 0), (precision, precision),
    ]

    acc_sum = np.zeros(len(base), dtype=int)
    for d_lat, d_lon in offsets:
        neighbor_lat = (base['lat_grid'] + d_lat).round(5)
        neighbor_lon = (base['lon_grid'] + d_lon).round(5)
        neighbor_keys = list(zip(neighbor_lat.values.astype(float),
                                  neighbor_lon.values.astype(float)))
        neighbor_counts = [look_dict.get(k, 0) for k in neighbor_keys]
        acc_sum += np.array(neighbor_counts, dtype=int)

    out = base.copy()
    out['grid_cell_key'] = (
        out[['lat_grid', 'lon_grid']]
        .round(5)
        .astype(str)
        .agg('|'.join, axis=1)
    )
    out['neighboring_cells_detection_count_prior_year'] = acc_sum
    return out[['grid_cell_key', 'neighboring_cells_detection_count_prior_year']]


def neighbor_sum_multi_features(base_cells_idx: pd.DataFrame,
                                 cell_stats: pd.DataFrame,
                                 value_columns: list,
                                 precision: float = 0.01) -> pd.DataFrame:
    """
    Compute sum of 8 neighboring cells' values for multiple feature columns.
    Generalized version of neighbor_sum_for_grid_cells.
    """
    base = base_cells_idx.copy()
    look = cell_stats.copy()

    for c in ['lat_grid', 'lon_grid']:
        base[c] = base[c].round(5)
        look[c] = look[c].round(5)

    look_indexed = look.set_index(['lat_grid', 'lon_grid'])

    look_dicts = {}
    for col in value_columns:
        look_dicts[col] = {
            (float(k[0]), float(k[1])): float(v)
            for k, v in look_indexed[col].to_dict().items()
        }

    offsets = [
        (-precision, -precision), (-precision, 0), (-precision, precision),
        (0, -precision), (0, precision),
        (precision, -precision), (precision, 0), (precision, precision),
    ]

    acc = {col: np.zeros(len(base), dtype=float) for col in value_columns}

    for d_lat, d_lon in offsets:
        neighbor_lat = (base['lat_grid'] + d_lat).round(5)
        neighbor_lon = (base['lon_grid'] + d_lon).round(5)
        neighbor_keys = list(zip(neighbor_lat.values.astype(float),
                                  neighbor_lon.values.astype(float)))
        for col in value_columns:
            vals = [look_dicts[col].get(k, 0) for k in neighbor_keys]
            acc[col] += np.array(vals, dtype=float)

    out = base.copy()
    out['grid_cell_key'] = (
        out[['lat_grid', 'lon_grid']]
        .round(5)
        .astype(str)
        .agg('|'.join, axis=1)
    )
    for col in value_columns:
        out[f'neighboring_{col}'] = acc[col].astype(int)

    return out[['grid_cell_key'] + [f'neighboring_{col}' for col in value_columns]]


# --------------------------
# Load CONUS history from yearly CSVs
# --------------------------
def load_conus_history_df(target_year: int) -> pd.DataFrame:
    """
    Load VIIRS detections for CONUS for years [target_year-5 .. target_year-1]
    from YEARLY_CONUS_DIR. Missing years are skipped.
    """
    frames = []
    for yr in range(target_year - 5, target_year):
        path = YEARLY_CONUS_DIR / f'viirs_detections_{yr}.csv'
        if not path.exists():
            print(f"[history] Missing CONUS CSV for {yr}: {path} (skipping)")
            continue

        print(f"[history] Loading CONUS detections for {yr}: {path}")
        df_y = pd.read_csv(path)
        df_y = ensure_datetime(df_y)

        if 'lat' not in df_y.columns and 'Lat' in df_y.columns:
            df_y = df_y.rename(columns={'Lat': 'lat'})
        if 'lon' not in df_y.columns and 'Lon' in df_y.columns:
            df_y = df_y.rename(columns={'Lon': 'lon'})

        if 'year' not in df_y.columns:
            df_y['year'] = df_y['date'].dt.year

        frames.append(df_y)

    if not frames:
        print("[history] No prior-year CONUS history found; using empty raw_df (features will be zero).")
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


# --------------------------
# Feature engineering (from past 5 years)
# --------------------------
def compute_raster_cell_features(current_df: pd.DataFrame,
                                  raw_df: pd.DataFrame,
                                  target_year: int) -> pd.DataFrame:
    """
    Compute grid-cell features (0.01 deg) for target_year detections.
    ALL features are computed from prior windows: target_year-5 .. target_year-1.
    """
    cur = ensure_datetime(current_df.copy())
    cur = make_grid_cell_key(cur)
    cur_cells = pd.Index(cur['grid_cell_key'].unique())

    features = pd.DataFrame(index=cur_cells)

    empty_defaults = dict(
        mean_frp=0.0, sd_frp=0.0,
        detection_count_year_prior=0,
        detection_count_5year_prior=0,
        months_detected_5year_prior=0,
        maximum_persistence_5year_prior=0,
        fraction_dn_detections=0.0,
        neighboring_cells_detection_count_prior_year=0,
        unique_calendar_months_5year_prior=0,
        unique_years_detected_5year_prior=0,
        neighboring_months_detected_5year_prior=0,
        neighboring_detection_count_5year_prior=0,
        neighboring_unique_calendar_months_5year_prior=0,
        neighboring_unique_years_detected_5year_prior=0,
    )

    if raw_df is None or raw_df.empty:
        features = features.assign(**empty_defaults)
        return features.reset_index().rename(columns={'index': 'grid_cell_key'})

    hist = ensure_datetime(raw_df.copy())
    if 'year' not in hist.columns and 'date' in hist.columns:
        hist['year'] = hist['date'].dt.year

    hist = make_grid_cell_key(hist)
    hist = hist[hist['date'].dt.year.between(target_year - 5, target_year - 1)]

    if hist.empty:
        features = features.assign(**empty_defaults)
        return features.reset_index().rename(columns={'index': 'grid_cell_key'})

    # FRP stats (5-year)
    frp_mean_5y = hist.groupby('grid_cell_key')['FRP'].mean().rename('mean_frp')
    frp_sd_5y = hist.groupby('grid_cell_key')['FRP'].std(ddof=0).fillna(0.0).rename('sd_frp')

    # 5-year counts & months
    det_count_5y = hist.groupby('grid_cell_key').size().rename('detection_count_5year_prior')
    hist['year_month'] = hist['date'].dt.to_period('M')
    months_5y = hist.groupby('grid_cell_key')['year_month'].nunique().rename('months_detected_5year_prior')

    hist['calendar_month'] = hist['date'].dt.month
    cal_months_5y = (
        hist.groupby('grid_cell_key')['calendar_month']
        .nunique()
        .rename('unique_calendar_months_5year_prior')
    )
    unique_years_5y = (
        hist.groupby('grid_cell_key')['year']
        .nunique()
        .rename('unique_years_detected_5year_prior')
    )

    streaks_5y = hist.groupby('grid_cell_key')['date'] \
        .apply(longest_consecutive_streak) \
        .rename('maximum_persistence_5year_prior')

    if 'DNFlag' in hist.columns:
        hist2 = hist.copy()
        hist2['is_night'] = map_is_night(hist2['DNFlag'])
        frac_dn_5y = hist2.groupby('grid_cell_key')['is_night'].mean().rename('fraction_dn_detections')
    else:
        frac_dn_5y = pd.Series(
            0.0, index=hist['grid_cell_key'].unique(), name='fraction_dn_detections'
        )

    base_cells = split_grid_cell_key(pd.Series(cur_cells, name='grid_cell_key'))

    # Prior-year counts & neighbor counts
    year_prior = hist[hist['date'].dt.year == (target_year - 1)]
    if not year_prior.empty:
        det_count_prior_year = year_prior.groupby('grid_cell_key').size().rename('detection_count_year_prior')

        counts_prior = (
            year_prior
            .groupby(['lat_grid', 'lon_grid'])
            .size()
            .reset_index(name='neighbor_count')
        )

        neighbor_feat = neighbor_sum_for_grid_cells(base_cells, counts_prior).set_index('grid_cell_key')
        neighbor_col = neighbor_feat['neighboring_cells_detection_count_prior_year']
    else:
        det_count_prior_year = pd.Series(0, index=cur_cells, name='detection_count_year_prior')
        neighbor_col = pd.Series(0, index=cur_cells, name='neighboring_cells_detection_count_prior_year')

    # 5-year neighbor features
    cell_stats_5y = (
        hist
        .groupby(['lat_grid', 'lon_grid'])
        .agg(
            months_detected_5year_prior=('year_month', 'nunique'),
            detection_count_5year_prior=('date', 'count'),
            unique_calendar_months_5year_prior=('calendar_month', 'nunique'),
            unique_years_detected_5year_prior=('year', 'nunique'),
        )
        .reset_index()
    )

    neighbor_multi = neighbor_sum_multi_features(
        base_cells,
        cell_stats_5y,
        ['months_detected_5year_prior', 'detection_count_5year_prior',
         'unique_calendar_months_5year_prior', 'unique_years_detected_5year_prior'],
    ).set_index('grid_cell_key')

    features = (
        features.join(frp_mean_5y, how='left')
        .join(frp_sd_5y, how='left')
        .join(det_count_prior_year, how='left')
        .join(det_count_5y, how='left')
        .join(months_5y, how='left')
        .join(streaks_5y, how='left')
        .join(frac_dn_5y, how='left')
        .join(neighbor_col, how='left')
        .join(cal_months_5y, how='left')
        .join(unique_years_5y, how='left')
        .join(neighbor_multi, how='left')
    )

    features = features.fillna(empty_defaults)

    return features.reset_index().rename(columns={'index': 'grid_cell_key'})


def _standardize_detection_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize case/naming for lat/lon/FRP/MeanDT/T4/T5/PixArea/DNFlag,
    coerce numeric columns, and derive is_night / NormFRP.
    Used by load_training_df, classify_tile, and classify_conus_year.
    """
    df = df.copy()

    rename_map = {}
    target_cols = {
        'frp': 'FRP', 'meandt': 'MeanDT', 't4': 'T4', 't5': 'T5',
        'pixarea': 'PixArea', 'dnflag': 'DNFlag', 'lat': 'lat', 'lon': 'lon',
    }
    for col in df.columns:
        if col.lower() in target_cols:
            rename_map[col] = target_cols[col.lower()]
    df = df.rename(columns=rename_map)

    for c in ['FRP', 'MeanDT', 'T4', 'T5', 'PixArea']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0.0)
        else:
            if c == 'FRP':
                print("WARNING: 'FRP' column missing. Training with FRP=0.")
            df[c] = 0.0

    if 'DNFlag' in df.columns:
        df['is_night'] = map_is_night(df['DNFlag'])
    else:
        df['is_night'] = 0

    df['NormFRP'] = np.where(df['PixArea'] > 0, df['FRP'] / df['PixArea'], 0.0)

    return df


def _score_split(y_true_det, y_pred_det, df_merged_cell) -> dict:
    """
    Compute detection- and cell-level Macro F1 + accuracy for one split.
    df_merged_cell must have 'classification' (ground truth) and 'cell_class' (prediction).
    """
    return {
        'det_f1_macro': float(f1_score(y_true_det, y_pred_det, average='macro')),
        'det_accuracy': float(accuracy_score(y_true_det, y_pred_det)),
        'cell_f1_macro': float(f1_score(df_merged_cell['classification'], df_merged_cell['cell_class'], average='macro')),
        'cell_accuracy': float(accuracy_score(df_merged_cell['classification'], df_merged_cell['cell_class'])),
    }


# --------------------------
# Model class (3-class)
# --------------------------
class RasterCellFireModel:
    def __init__(self, year=2017, tile='CONUS',
                 ml_data_dir=ML_DATA_DIR,
                 viirs_tiles_dir=VIIRS_TILES_DIR,
                 cell_aggregator='median'):
        """
        cell_aggregator: 'mean' | 'median' | 'majority'
        """
        if cell_aggregator not in {'mean', 'median', 'majority'}:
            raise ValueError("cell_aggregator must be one of: 'mean', 'median', 'majority'")

        self.year = year
        self.tile = tile
        self.ml_data_dir = Path(ml_data_dir)
        self.viirs_tiles_dir = Path(viirs_tiles_dir)
        self.cell_aggregator = cell_aggregator

        self.model = None
        self.decision_threshold_ = None  # not used in multi-class argmax

        # Default full feature set. Override per-run via
        # train_eval_60_20_20(..., feature_columns=[...]) for feature-subset comparisons.
        self.feature_columns = list(DEFAULT_FEATURE_COLUMNS)

    def _training_parquet_path(self):
        return self.ml_data_dir / f'fire_detections_classified_agri_{self.year}_CONUS.parquet'

    def _tile_parquet_path(self, tile):
        return self.viirs_tiles_dir / f'tile={tile}' / 'data.parquet'

    def _default_model_dir(self):
        return self.ml_data_dir / f'test_model_grid_{self.cell_aggregator}_{self.tile}'

    def load_training_df(self):
        path = self._training_parquet_path()
        print(f"Loading labeled training data (agri-aware): {path}")
        if not Path(path).exists():
            raise FileNotFoundError(f"Training parquet not found at: {path}")

        df = pd.read_parquet(path)
        df = ensure_datetime(df)

        if 'year' not in df.columns and 'date' in df.columns:
            df['year'] = df['date'].dt.year

        df = df[df['year'] == self.year].copy()
        df = make_grid_cell_key(df)
        df = _standardize_detection_columns(df)

        df = df[df['classification'].isin(CLASS_LABELS)].copy()
        return df

    def load_tile_raw_df(self, tile):
        path = self._tile_parquet_path(tile)
        if not path.exists():
            print(f"Warning: raw tile data not found at {path}. Historical features will be zero.")
            return pd.DataFrame()
        print(f"Loading tile raw detections: {path}")
        return pd.read_parquet(path)

    def prepare_training_data(self, feature_columns=None):
        feature_columns = feature_columns or self.feature_columns

        train_df = self.load_training_df()
        raw_df = load_conus_history_df(self.year)
        features_df = compute_raster_cell_features(train_df, raw_df, self.year)

        df = train_df.merge(features_df, on='grid_cell_key', how='left')
        y = df['classification'].map(LABEL_TO_ID).astype(int)

        for fc in feature_columns:
            if fc not in df.columns:
                df[fc] = 0
        X = df[feature_columns].copy().fillna(0)

        print(f"Prepared training X shape: {X.shape}, y shape: {y.shape}")
        print("Class distribution in training labels:")
        print(df['classification'].value_counts())
        return X, y, df

    def _aggregate_cell_probs(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate detection-level probabilities per cell and produce
        a cell-level predicted class.
        """
        if self.cell_aggregator in {'mean', 'median'}:
            cell_probs = (
                df
                .groupby('grid_cell_key')[['prob_static', 'prob_vegetation', 'prob_agriculture']]
                .agg(self.cell_aggregator)
            )
        else:  # majority
            df = df.copy()
            df['pred_class_det'] = df[['prob_static', 'prob_vegetation', 'prob_agriculture']].values.argmax(axis=1)
            cell_majority = (
                df
                .groupby('grid_cell_key')['pred_class_det']
                .agg(lambda x: x.value_counts().index[0])
                .rename('cell_class_id')
            )
            cell_probs = pd.DataFrame(index=cell_majority.index)
            for cls_name, cls_id in LABEL_TO_ID.items():
                short = cls_name.split('_')[0]
                cell_probs[f'prob_{short}'] = (cell_majority == cls_id).astype(float)

        col_to_label = {
            'prob_static': 'static_heat_source',
            'prob_vegetation': 'vegetation_fire',
            'prob_agriculture': 'agriculture_fire',
        }
        idxmax_cols = ['prob_static', 'prob_vegetation', 'prob_agriculture']
        cell_probs['cell_class_col'] = cell_probs[idxmax_cols].idxmax(axis=1)
        cell_probs['cell_class'] = cell_probs['cell_class_col'].map(col_to_label)
        return cell_probs

    def _predict_and_merge(self, X, df_split):
        """Predict class probabilities and return the df merged with cell-level predictions."""
        proba = self.model.predict_proba(X)
        df_split = df_split.copy()
        df_split['prob_static'] = proba[:, LABEL_TO_ID['static_heat_source']]
        df_split['prob_vegetation'] = proba[:, LABEL_TO_ID['vegetation_fire']]
        df_split['prob_agriculture'] = proba[:, LABEL_TO_ID['agriculture_fire']]

        cell_probs = self._aggregate_cell_probs(df_split)
        df_merged = df_split.merge(cell_probs, on='grid_cell_key', how='left')
        return df_merged

    def train_eval_60_20_20(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        full_df: pd.DataFrame,
        run_name: str,
        feature_columns: list = None,
        rf_params: dict = None,
    ):
        """
        Trains on 60% train, picks the best cell aggregator + reports
        Macro F1 and accuracy for train / val / test at both detection
        and cell level, and computes permutation importance (Macro F1
        and accuracy) plus per-class F1 permutation importance on the
        20% validation split. Saves all artifacts under models/{run_name}.

        Pass feature_columns=[...] to run a specific feature subset
        (e.g. the 12- or 8-feature subsets) without changing
        self.feature_columns.

        Pass rf_params={...} to override any RandomForestClassifier
        kwarg (e.g. {'min_samples_leaf': 4}) once hyperparameters are
        locked in; unspecified keys fall back to the defaults below.
        """
        feature_columns = feature_columns or self.feature_columns
        self.feature_columns = feature_columns  # keep in sync for saving/loading

        default_rf_params = dict(
            n_estimators=500,
            max_depth=30,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1,
        )
        default_rf_params.update(rf_params or {})
        rf_params = default_rf_params

        output_dir = self.ml_data_dir / "models" / run_name
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Model directory: {output_dir}")
        print(f"Using {len(feature_columns)} features: {feature_columns}")

        # --- 1. 60 / 20 / 20 STRATIFIED SPLIT ---
        X_train, X_temp, y_train, y_temp, df_train, df_temp = train_test_split(
            X, y, full_df, test_size=0.40, random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test, df_val, df_test = train_test_split(
            X_temp, y_temp, df_temp, test_size=0.50, random_state=42, stratify=y_temp
        )

        print("Dataset split:")
        print(f"   - Train (60%): {len(X_train):,} samples")
        print(f"   - Val   (20%): {len(X_val):,} samples")
        print(f"   - Test  (20%): {len(X_test):,} samples")

        # --- 2. TRAIN MODEL ON 60% TRAIN SET ---
        print("\nTraining on the 60% training split...")
        print(f"RF params: {rf_params}")
        self.model = RandomForestClassifier(**rf_params)
        self.model.fit(X_train, y_train)

        # --- 3. EVALUATE AGGREGATORS ON 20% VALIDATION SET ---
        print("\nComparing cell aggregators on the 20% validation split...")
        aggregator_results = {}
        best_aggregator = None
        best_val_f1 = -1.0

        val_proba = self.model.predict_proba(X_val)
        df_val_proba = df_val.copy()
        df_val_proba['prob_static'] = val_proba[:, LABEL_TO_ID['static_heat_source']]
        df_val_proba['prob_vegetation'] = val_proba[:, LABEL_TO_ID['vegetation_fire']]
        df_val_proba['prob_agriculture'] = val_proba[:, LABEL_TO_ID['agriculture_fire']]

        for agg in ['median', 'mean', 'majority']:
            self.cell_aggregator = agg
            val_cell_probs = self._aggregate_cell_probs(df_val_proba)
            df_val_merged = df_val_proba.merge(val_cell_probs, on='grid_cell_key', how='left')

            macro_f1 = f1_score(df_val_merged['classification'], df_val_merged['cell_class'], average='macro')
            acc = accuracy_score(df_val_merged['classification'], df_val_merged['cell_class'])

            aggregator_results[agg] = {'macro_f1': float(macro_f1), 'accuracy': float(acc)}
            print(f"   - Aggregator [{agg.upper()}]: Val Macro F1 = {macro_f1:.4f} | Accuracy = {acc:.4f}")

            if macro_f1 > best_val_f1:
                best_val_f1 = macro_f1
                best_aggregator = agg

        print(f"Best aggregator on validation split: {best_aggregator} (macro F1 = {best_val_f1:.4f})")
        self.cell_aggregator = best_aggregator

        # --- 4. TRAIN / VAL / TEST SCORES (Macro F1 + Accuracy, det + cell level) ---
        print("\nScoring all splits (macro F1 and accuracy)...")

        df_train_merged = self._predict_and_merge(X_train, df_train)
        train_scores = _score_split(y_train, self.model.predict(X_train), df_train_merged)

        df_val_merged = self._predict_and_merge(X_val, df_val)
        val_scores = _score_split(y_val, self.model.predict(X_val), df_val_merged)

        df_test_merged = self._predict_and_merge(X_test, df_test)
        test_scores = _score_split(y_test, self.model.predict(X_test), df_test_merged)

        for split_name, scores in [('Train', train_scores), ('Val', val_scores), ('Test', test_scores)]:
            print(f"   - {split_name}: Det F1={scores['det_f1_macro']:.4f} Acc={scores['det_accuracy']:.4f} "
                  f"| Cell F1={scores['cell_f1_macro']:.4f} Acc={scores['cell_accuracy']:.4f}")

        print(f"\n   Train-Val gap (cell F1): {train_scores['cell_f1_macro'] - val_scores['cell_f1_macro']:.4f}")

        # --- 5. GINI + PERMUTATION IMPORTANCE ON 20% VALIDATION SET (Macro F1 & Accuracy) ---
        print("\nComputing Gini and permutation importance on the validation split...")
        print("   (this may take a few minutes with 500 trees)")

        gini_df = pd.DataFrame({
            'feature': feature_columns,
            'gini_importance': self.model.feature_importances_,
        })

        perm_f1 = permutation_importance(
            self.model, X_val, y_val,
            n_repeats=10, random_state=42, n_jobs=-1, scoring='f1_macro',
        )
        perm_acc = permutation_importance(
            self.model, X_val, y_val,
            n_repeats=10, random_state=42, n_jobs=-1, scoring='accuracy',
        )

        combined = gini_df.copy()
        combined['perm_f1_macro_mean'] = perm_f1.importances_mean
        combined['perm_f1_macro_std'] = perm_f1.importances_std
        combined['perm_accuracy_mean'] = perm_acc.importances_mean
        combined['perm_accuracy_std'] = perm_acc.importances_std

        # Per-class F1 permutation importance (validation)
        for cls_name, cls_id in LABEL_TO_ID.items():
            print(f"   - Computing per-class permutation importance for: {cls_name}...")

            def cls_f1(y_true, y_pred, cid=cls_id):
                return f1_score(y_true, y_pred, average=None, labels=[cid])[0]

            scorer = make_scorer(cls_f1)
            perm_cls = permutation_importance(
                self.model, X_val, y_val,
                n_repeats=10, random_state=42, n_jobs=-1, scoring=scorer,
            )
            combined[f'perm_{cls_name}_f1_mean'] = perm_cls.importances_mean
            combined[f'perm_{cls_name}_f1_std'] = perm_cls.importances_std

        combined = combined.sort_values('perm_f1_macro_mean', ascending=False)

        importance_csv_path = output_dir / f"importance_combined_validation_{self.year}.csv"
        combined.to_csv(importance_csv_path, index=False)
        print(f"Saved Gini and permutation importance to {importance_csv_path.name}")

        print("\nTop-10 features by validation permutation importance (Macro F1):")
        print(combined[['feature', 'gini_importance', 'perm_f1_macro_mean', 'perm_accuracy_mean']].head(10).to_string(index=False))

        # --- 6. SAVE MODEL ARTIFACTS ---
        joblib.dump(self.model, output_dir / 'fire_classifier_grid.pkl')

        with open(output_dir / 'feature_columns.txt', 'w') as f:
            f.write('\n'.join(feature_columns))

        meta = {
            'year': self.year,
            'tile': self.tile,
            'run_name': run_name,
            'split_ratio': '60_20_20',
            'num_features': len(feature_columns),
            'feature_columns': feature_columns,
            'rf_params': rf_params,
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
            'best_aggregator': best_aggregator,
            'aggregator_val_results': aggregator_results,
            'train_scores': train_scores,
            'val_scores': val_scores,
            'test_scores': test_scores,
            'class_labels': CLASS_LABELS,
        }
        with open(output_dir / 'meta.json', 'w') as f:
            json.dump(meta, f, indent=2)

        print(f"\nSaved model outputs to: {output_dir}")
        return combined

    def save(self, model_dir=None):
        if model_dir is None:
            model_dir = self._default_model_dir()
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.model, model_dir / 'fire_classifier_grid.pkl')
        with open(model_dir / 'feature_columns.txt', 'w') as f:
            f.write('\n'.join(self.feature_columns))

        meta = {
            'year': self.year,
            'tile': self.tile,
            'feature_columns': self.feature_columns,
            'features_from': 'past_5_years_only',
            'grid_precision': 0.01,
            'decision_threshold': self.decision_threshold_,
            'cell_aggregator': self.cell_aggregator,
            'class_labels': CLASS_LABELS,
        }
        with open(model_dir / 'meta.json', 'w') as f:
            json.dump(meta, f, indent=2)
        print(f"Saved model and artifacts to {model_dir}")

    def load(self, model_dir=None):
        if model_dir is None:
            model_dir = self._default_model_dir()
        model_dir = Path(model_dir)

        self.model = joblib.load(model_dir / 'fire_classifier_grid.pkl')
        with open(model_dir / 'feature_columns.txt', 'r') as f:
            self.feature_columns = [line.strip() for line in f if line.strip()]

        meta_path = model_dir / 'meta.json'
        if meta_path.exists():
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            self.decision_threshold_ = meta.get('decision_threshold', None)
            self.cell_aggregator = meta.get('cell_aggregator', self.cell_aggregator)

        print(f"Loaded model from {model_dir} (aggregator={self.cell_aggregator})")

    def classify_tile(self, tile, target_year, output_csv=None):
        """
        Apply the trained CONUS model to a specific tile for target_year,
        producing 3-class predictions (static / vegetation / agriculture).
        """
        if self.model is None:
            raise RuntimeError("Model not loaded/trained. Call train_eval_60_20_20() or load().")

        raw_df = self.load_tile_raw_df(tile)
        raw_df = ensure_datetime(raw_df)
        if 'year' not in raw_df.columns and 'date' in raw_df.columns:
            raw_df['year'] = raw_df['date'].dt.year

        current_df = raw_df[raw_df['year'] == target_year].copy()
        if current_df.empty:
            raise ValueError(f"No detections in {tile} for year {target_year}.")

        features_df = compute_raster_cell_features(current_df, raw_df, target_year)

        current_df = make_grid_cell_key(current_df)
        current_df = _standardize_detection_columns(current_df)

        merged = current_df.merge(features_df, on='grid_cell_key', how='left')
        for fc in self.feature_columns:
            if fc not in merged.columns:
                merged[fc] = 0
        X = merged[self.feature_columns].fillna(0.0)

        proba = self.model.predict_proba(X)
        merged['prob_static'] = proba[:, LABEL_TO_ID['static_heat_source']]
        merged['prob_vegetation'] = proba[:, LABEL_TO_ID['vegetation_fire']]
        merged['prob_agriculture'] = proba[:, LABEL_TO_ID['agriculture_fire']]

        cell_probs = self._aggregate_cell_probs(merged)
        merged = merged.merge(cell_probs, on='grid_cell_key', how='left')

        merged['pred_class'] = merged['cell_class']
        merged['pred_is_static'] = (merged['pred_class'] == 'static_heat_source').astype(int)
        merged['pred_is_vegetation'] = (merged['pred_class'] == 'vegetation_fire').astype(int)
        merged['pred_is_agriculture'] = (merged['pred_class'] == 'agriculture_fire').astype(int)

        if output_csv is None:
            output_csv = self.ml_data_dir / f'predictions_grid_{tile}_{target_year}_{self.cell_aggregator}_cell.csv'
        output_csv = Path(output_csv)
        merged.to_csv(output_csv, index=False)
        print(f"Saved tile-level predictions: {output_csv}")
        return merged

    def classify_conus_year(self, target_year, output_path=None):
        """
        Apply the trained model to ALL CONUS detections for a given year,
        using 3-class predictions (static / vegetation / agriculture) with
        cell-level aggregation.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded/trained. Call train_eval_60_20_20() or load().")

        cur_path = YEARLY_CONUS_DIR / f'viirs_detections_{target_year}.csv'
        if not cur_path.exists():
            raise FileNotFoundError(f"Current-year CONUS file not found: {cur_path}")

        print(f"[CONUS] Loading current detections for {target_year}: {cur_path}")
        current_df = pd.read_csv(cur_path)
        current_df = ensure_datetime(current_df)

        if 'lat' not in current_df.columns and 'Lat' in current_df.columns:
            current_df = current_df.rename(columns={'Lat': 'lat'})
        if 'lon' not in current_df.columns and 'Lon' in current_df.columns:
            current_df = current_df.rename(columns={'Lon': 'lon'})

        if 'year' not in current_df.columns:
            current_df['year'] = current_df['date'].dt.year

        current_df = current_df[current_df['year'] == target_year].copy()
        if current_df.empty:
            raise ValueError(f"No detections found in CONUS CSV for year {target_year}.")

        hist_df = load_conus_history_df(target_year)
        features_df = compute_raster_cell_features(current_df, hist_df, target_year)

        current_df = make_grid_cell_key(current_df)
        current_df = _standardize_detection_columns(current_df)

        merged = current_df.merge(features_df, on='grid_cell_key', how='left')
        for fc in self.feature_columns:
            if fc not in merged.columns:
                merged[fc] = 0
        X = merged[self.feature_columns].fillna(0.0)

        proba = self.model.predict_proba(X)
        merged['prob_static'] = proba[:, LABEL_TO_ID['static_heat_source']]
        merged['prob_vegetation'] = proba[:, LABEL_TO_ID['vegetation_fire']]
        merged['prob_agriculture'] = proba[:, LABEL_TO_ID['agriculture_fire']]

        cell_probs = self._aggregate_cell_probs(merged)
        merged = merged.merge(cell_probs, on='grid_cell_key', how='left')

        merged['pred_class'] = merged['cell_class']
        merged['pred_is_static'] = (merged['pred_class'] == 'static_heat_source').astype(int)
        merged['pred_is_vegetation'] = (merged['pred_class'] == 'vegetation_fire').astype(int)
        merged['pred_is_agriculture'] = (merged['pred_class'] == 'agriculture_fire').astype(int)
        merged['cell_aggregator'] = self.cell_aggregator

        if output_path is None:
            output_path = self.ml_data_dir / f'predictions_CONUS_{target_year}_{self.cell_aggregator}_cell.parquet'

        output_path = Path(output_path)
        if output_path.suffix.lower() == '.parquet':
            merged.to_parquet(output_path, index=False)
        else:
            merged.to_csv(output_path, index=False)

        print(f"[CONUS] Saved predictions: {output_path}")
        return merged


def summarize_predictions(pred_path):
    """
    Quick summary of a predictions file (tile or CONUS).

    Prints:
      - total detections
      - counts per predicted class
      - if 'classification' (ground truth) is present, also a confusion matrix.
    """
    pred_path = Path(pred_path)
    if not pred_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {pred_path}")

    if pred_path.suffix.lower() == '.parquet':
        df = pd.read_parquet(pred_path)
    else:
        df = pd.read_csv(pred_path)

    print(f"\nSummary for predictions file: {pred_path}")
    print("Total detections:", len(df))

    if 'pred_class' in df.columns:
        print("\nPredicted class counts:")
        print(df['pred_class'].value_counts())
    else:
        print("\nNo 'pred_class' column found in file.")

    if 'classification' in df.columns and 'pred_class' in df.columns:
        print("\nConfusion matrix (ground truth vs predicted):")
        print(pd.crosstab(df['classification'], df['pred_class']))
    else:
        print("\nNo ground-truth 'classification' column found; skipping confusion matrix.")


# --------------------------
# Example usage for feature-subset comparisons
# --------------------------
if __name__ == "__main__":
    model = RasterCellFireModel(year=2017, cell_aggregator='mean')
    X, y, full_df = model.prepare_training_data()  # full 16-feature set

    # Full feature set
    model.train_eval_60_20_20(X, y, full_df, run_name="16_features_full_run")

    # --- Feature-subset combos ---
    # Fill in the 12- and 8-feature lists, then
    # re-slice X (and refetch full_df's needed columns are already present)
    # before rerunning train_eval_60_20_20 with feature_columns=<subset>.
    #
    # FEATURES_12 = [...]
    # X_12 = X[FEATURES_12]
    # model.train_eval_60_20_20(X_12, y, full_df, run_name="12_features_run", feature_columns=FEATURES_12)
    #
    # FEATURES_8 = [...]
    # X_8 = X[FEATURES_8]
    # model.train_eval_60_20_20(X_8, y, full_df, run_name="8_features_run", feature_columns=FEATURES_8)
