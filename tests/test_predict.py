"""
Tests for Final Holdout Dataset Prediction Pipeline.

Verifies:
1. Output CSV file existence and exact schema (record_id,prediction).
2. Exactly 250 prediction records (251 total lines including header).
3. All expected record IDs (R50001 through R50250) present without duplicates.
4. Correct sequential record ordering matching holdout_features.csv.
5. Completeness: zero missing, null, NaN, or infinite predictions.
6. Physical validity: all predicted delivery times are strictly positive floats.
7. Production model loading and inference capability on holdout schema.
8. Deterministic reproducibility across multiple prediction runs.
9. Immutability of raw holdout features dataset.
"""

import hashlib
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import pytest

from src.mp191.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.mp191.predict import (
    EXPECTED_RECORD_COUNT,
    HOLDOUT_SHA256,
    generate_holdout_predictions,
    verify_holdout_data_hash,
)

PREDICTIONS_PATH = Path("predictions/holdout_predictions.csv")
HOLDOUT_PATH = Path("data/raw/holdout_features.csv")
MODEL_PATH = Path("models/model.joblib")


class TestHoldoutPredictionsIntegrity:
    """Tests the generated predictions/holdout_predictions.csv file."""

    def test_output_file_exists(self):
        assert PREDICTIONS_PATH.exists(), f"File {PREDICTIONS_PATH} does not exist!"

    def test_exact_output_schema_and_columns(self):
        df = pd.read_csv(PREDICTIONS_PATH)
        assert list(df.columns) == ["record_id", "prediction"], (
            f"Expected columns ['record_id', 'prediction'], got {list(df.columns)}"
        )

    def test_exact_record_count(self):
        df = pd.read_csv(PREDICTIONS_PATH)
        assert len(df) == EXPECTED_RECORD_COUNT, (
            f"Expected {EXPECTED_RECORD_COUNT} predictions, got {len(df)}"
        )

        # Also verify line count of the raw CSV file
        with open(PREDICTIONS_PATH, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        assert len(lines) == EXPECTED_RECORD_COUNT + 1, (
            f"Expected {EXPECTED_RECORD_COUNT + 1} lines in CSV, got {len(lines)}"
        )

    def test_all_expected_record_ids_present_without_duplicates(self):
        df = pd.read_csv(PREDICTIONS_PATH)
        expected_ids = [f"R{50001 + i}" for i in range(EXPECTED_RECORD_COUNT)]
        actual_ids = list(df["record_id"])

        assert len(actual_ids) == len(set(actual_ids)), "Duplicate record_ids detected!"
        assert actual_ids == expected_ids, "Mismatch in expected record_id sequence!"

    def test_no_missing_or_null_predictions(self):
        df = pd.read_csv(PREDICTIONS_PATH)
        assert not df["record_id"].isnull().any(), "Null record_id detected!"
        assert not df["prediction"].isnull().any(), "Null prediction detected!"

    def test_no_nan_or_infinite_predictions(self):
        df = pd.read_csv(PREDICTIONS_PATH)
        preds = df["prediction"].values
        assert np.all(np.isfinite(preds)), "Non-finite predictions detected (NaN or inf)!"

    def test_all_predictions_strictly_positive(self):
        df = pd.read_csv(PREDICTIONS_PATH)
        preds = df["prediction"].values
        assert np.all(preds > 0.0), f"Found non-positive predictions: min={preds.min()}"

    def test_correct_record_ordering_matches_holdout_features(self):
        df_preds = pd.read_csv(PREDICTIONS_PATH)
        df_holdout = pd.read_csv(HOLDOUT_PATH)
        assert list(df_preds["record_id"]) == list(df_holdout["record_id"]), (
            "Predictions record_id order does not strictly match holdout_features.csv!"
        )


class TestHoldoutPredictionPipelineFunctionality:
    """Tests the prediction generator function and model inference."""

    def test_holdout_raw_data_hash_unmodified(self):
        current_hash = hashlib.sha256(HOLDOUT_PATH.read_bytes()).hexdigest()
        assert current_hash == HOLDOUT_SHA256, (
            f"Raw holdout features dataset was modified! Got {current_hash}, expected {HOLDOUT_SHA256}"
        )

    def test_deterministic_prediction_reproducibility(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_out1 = Path(tmp_dir) / "preds1.csv"
            tmp_out2 = Path(tmp_dir) / "preds2.csv"

            df1, hash1 = generate_holdout_predictions(output_path=str(tmp_out1))
            df2, hash2 = generate_holdout_predictions(output_path=str(tmp_out2))

            assert hash1 == hash2, "Prediction generation is non-deterministic!"
            np.testing.assert_array_equal(df1["prediction"].values, df2["prediction"].values)

    def test_missing_feature_column_rejected(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_holdout_path = Path(tmp_dir) / "bad_holdout.csv"
            df_bad = pd.read_csv(HOLDOUT_PATH).drop(columns=["temp_c"])
            df_bad.to_csv(bad_holdout_path, index=False)

            with pytest.raises(KeyError, match="Missing required feature columns"):
                generate_holdout_predictions(
                    holdout_path=str(bad_holdout_path),
                    output_path=str(Path(tmp_dir) / "out.csv"),
                    verify_hash=False,
                )

    def test_target_column_in_holdout_rejected(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            leaked_path = Path(tmp_dir) / "leaked_holdout.csv"
            df_leaked = pd.read_csv(HOLDOUT_PATH)
            df_leaked["delivery_min"] = 50.0
            df_leaked.to_csv(leaked_path, index=False)

            with pytest.raises(ValueError, match="Target column 'delivery_min' must not be present"):
                generate_holdout_predictions(
                    holdout_path=str(leaked_path),
                    output_path=str(Path(tmp_dir) / "out.csv"),
                    verify_hash=False,
                )
