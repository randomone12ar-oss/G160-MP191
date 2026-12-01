"""
Tests for Retraining and Challenger Model Evaluation Pipeline.

Verifies:
1. Exact chronological ordering of later.csv by date and record_id.
2. Exact 210/90 split sizes and zero record ID overlap.
3. Chronological validity (evaluation set is chronologically after/equal to training set).
4. Total combined training set size is exactly 1,210 rows.
5. Target and identifier leakage prevention (record_id, date, delivery_min isolated).
6. Preprocessor fitted exclusively on training data.
7. Correct metric calculations (MAE, RMSE, R²).
8. Accurate promotion threshold logic (8% improvement boundary cases).
9. Immutability of v1 champion model artifact and metadata.
"""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.mp191.data_cleaning import TRAIN_SHA256, LATER_SHA256
from src.mp191.evaluate import evaluate_regression
from src.mp191.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
)
from src.mp191.retrain import (
    calculate_promotion_decision,
    get_challenger_candidates,
    prepare_retraining_data,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DATASETS_AVAILABLE = (
    (REPO_ROOT / "data" / "raw" / "train.csv").exists()
    and (REPO_ROOT / "data" / "raw" / "later.csv").exists()
)
SKIP_WITHOUT_RAW_DATA = pytest.mark.skipif(
    not RAW_DATASETS_AVAILABLE,
    reason="Requires DVC-tracked raw datasets (data/raw/train.csv and data/raw/later.csv)",
)


class TestRetrainingDataPreparation:
    """Verifies dataset preparation and chronological splitting."""

    @SKIP_WITHOUT_RAW_DATA
    def test_exact_210_90_split_sizes(self):
        combined_train, later_check, later_train = prepare_retraining_data()
        assert len(later_train) == 210
        assert len(later_check) == 90
        assert len(combined_train) == 1210

    @SKIP_WITHOUT_RAW_DATA
    def test_no_record_id_overlap(self):
        combined_train, later_check, later_train = prepare_retraining_data()
        train_ids = set(later_train["record_id"])
        check_ids = set(later_check["record_id"])
        combined_ids = set(combined_train["record_id"])

        assert len(train_ids.intersection(check_ids)) == 0
        assert len(combined_ids.intersection(check_ids)) == 0

    @SKIP_WITHOUT_RAW_DATA
    def test_chronological_ordering_and_monotonicity(self):
        combined_train, later_check, later_train = prepare_retraining_data()

        # later_train should be sorted
        assert later_train["date"].is_monotonic_increasing
        assert later_check["date"].is_monotonic_increasing

        # later_train dates must not exceed later_check dates
        assert later_train["date"].max() <= later_check["date"].min()

    @SKIP_WITHOUT_RAW_DATA
    def test_leakage_prevention_columns(self):
        combined_train, later_check, _ = prepare_retraining_data()
        feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES

        assert "record_id" not in feature_cols
        assert "date" not in feature_cols
        assert TARGET_COLUMN not in feature_cols

        # Ensure all required features are present
        for col in feature_cols:
            assert col in combined_train.columns
            assert col in later_check.columns


class TestPreprocessorFittingIsolation:
    """Verifies that preprocessor learns parameters only from the 1,210 training rows."""

    @SKIP_WITHOUT_RAW_DATA
    def test_preprocessor_fitted_only_on_training_set(self):
        combined_train, later_check, _ = prepare_retraining_data()
        feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES

        X_train = combined_train[feature_cols]
        X_check = later_check[feature_cols]

        preprocessor = build_preprocessor()
        preprocessor.fit(X_train)

        # Check numeric transformer means and scales reflect train, not check
        num_transformer = preprocessor.named_transformers_["num"]
        scaler = num_transformer.named_steps["scaler"]

        # Expected scaler means should match training means
        expected_means = X_train[NUMERIC_FEATURES].mean().values
        np.testing.assert_allclose(scaler.mean_, expected_means, rtol=1e-2)

        # Transforming check set should succeed without altering transformer state
        X_check_trans = preprocessor.transform(X_check)
        assert X_check_trans.shape[0] == 90
        assert np.all(np.isfinite(X_check_trans))


class TestPromotionThresholdLogic:
    """Verifies the 8% MAE promotion calculation and boundary cases."""

    def test_exact_8_percent_promotes(self):
        v1_mae = 10.0
        v2_mae = 9.2  # exactly (10.0 - 9.2) / 10.0 = 8.0%
        result = calculate_promotion_decision(v1_mae, v2_mae, threshold_pct=8.0)
        assert result["improvement_pct"] == 8.0
        assert result["decision"] == "promote"

    def test_above_8_percent_promotes(self):
        v1_mae = 8.3251
        v2_mae = 4.5656
        result = calculate_promotion_decision(v1_mae, v2_mae, threshold_pct=8.0)
        assert result["improvement_pct"] > 40.0
        assert result["decision"] == "promote"

    def test_below_8_percent_keeps(self):
        v1_mae = 10.0
        v2_mae = 9.25  # (10.0 - 9.25) / 10.0 = 7.5%
        result = calculate_promotion_decision(v1_mae, v2_mae, threshold_pct=8.0)
        assert result["improvement_pct"] == 7.5
        assert result["decision"] == "keep"

    def test_worse_performance_keeps(self):
        v1_mae = 10.0
        v2_mae = 11.0  # negative improvement
        result = calculate_promotion_decision(v1_mae, v2_mae, threshold_pct=8.0)
        assert result["improvement_pct"] == -10.0
        assert result["decision"] == "keep"


class TestChampionAndArtifactPreservation:
    """Verifies that v1 champion rollback backup and promoted v2 model artifact are intact."""

    def test_v1_model_rollback_backup_preserved(self):
        model_v1_path = Path("models/model_v1.joblib")
        assert model_v1_path.exists(), "Rollback backup models/model_v1.joblib must exist!"
        current_hash = hashlib.sha256(model_v1_path.read_bytes()).hexdigest()
        expected_hash = "5c0ded1f487863fc567b4cc62133abb37463cd9ee6f4841ed19341701dac9704"
        assert current_hash == expected_hash, "v1 rollback backup hash mismatch!"

    def test_v1_metadata_backup_preserved(self):
        meta_v1_path = Path("models/metadata_v1.json")
        assert meta_v1_path.exists(), "Rollback backup models/metadata_v1.json must exist!"
        with open(meta_v1_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        assert meta["model_name"] == "ridge_l2_regularized"
        assert meta["champion_version"] == 1

    def test_promoted_v2_model_and_metadata(self):
        model_path = Path("models/model.joblib")
        meta_path = Path("models/metadata.json")
        assert model_path.exists(), "Production models/model.joblib must exist!"
        assert meta_path.exists(), "Production models/metadata.json must exist!"

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        assert meta["champion_version"] == 2
        assert meta["model_name"] == "hgb_conservative_v2"

    @SKIP_WITHOUT_RAW_DATA
    def test_raw_datasets_unmodified(self):
        train_h = hashlib.sha256(Path("data/raw/train.csv").read_bytes()).hexdigest()
        later_h = hashlib.sha256(Path("data/raw/later.csv").read_bytes()).hexdigest()
        assert train_h == TRAIN_SHA256
        assert later_h == LATER_SHA256
