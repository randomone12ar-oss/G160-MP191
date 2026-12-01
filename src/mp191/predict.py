"""
Batch Prediction Pipeline for MP191 Final Holdout Features.

Client: Kochi Dabba Relay Union
Project ID: G160 MP191
Target: delivery_min

This module loads the production champion model (models/model.joblib, Version 2)
and generates batch delivery time predictions for the unseen evaluation holdout dataset
(data/raw/holdout_features.csv), saving the results to predictions/holdout_predictions.csv.

Specifications & Guardrails:
1. Validates input schema and verifies cryptographic SHA-256 hash.
2. Extracts exactly the 8 prediction features, preserving record_id ordering.
3. Applies the fitted preprocessing + estimator pipeline without refitting.
4. Asserts that all 250 predictions are finite, strictly positive floats.
5. Emits exactly two columns: 'record_id,prediction' with no index or extra metadata.
"""

import hashlib
from pathlib import Path
from typing import Optional, Tuple
import joblib
import numpy as np
import pandas as pd

from src.mp191.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

HOLDOUT_SHA256 = "77a6518ca85c9585547c09d631ccbafe5e67ea0db6e9ef840b20bb2b0357807f"
EXPECTED_RECORD_COUNT = 250
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def verify_holdout_data_hash(file_path: Path, expected_hash: str = HOLDOUT_SHA256) -> None:
    """Verifies that the holdout file is identical to the verified raw dataset."""
    if not file_path.exists():
        raise FileNotFoundError(f"Holdout file not found at: {file_path}")
    current_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()
    if current_hash != expected_hash:
        raise ValueError(
            f"Holdout dataset hash mismatch for {file_path}! "
            f"Expected {expected_hash}, got {current_hash}"
        )


def generate_holdout_predictions(
    model_path: str = "models/model.joblib",
    holdout_path: str = "data/raw/holdout_features.csv",
    output_path: str = "predictions/holdout_predictions.csv",
    verify_hash: bool = True,
) -> Tuple[pd.DataFrame, str]:
    """
    Generates predictions for all holdout records and saves them to a clean CSV.

    Returns:
    - predictions_df (pd.DataFrame): 2-column DataFrame with ['record_id', 'prediction'].
    - output_hash (str): SHA-256 hash of the generated predictions CSV.
    """
    model_file = Path(model_path)
    holdout_file = Path(holdout_path)
    output_file = Path(output_path)

    # 1. Verify model and input data existence
    if not model_file.exists():
        raise FileNotFoundError(f"Champion model artifact not found at: {model_file}")

    if verify_hash:
        verify_holdout_data_hash(holdout_file, HOLDOUT_SHA256)

    # 2. Load model and holdout data
    pipeline = joblib.load(model_file)
    df_holdout = pd.read_csv(holdout_file)

    # 3. Input validation
    if len(df_holdout) != EXPECTED_RECORD_COUNT:
        raise ValueError(
            f"Expected exactly {EXPECTED_RECORD_COUNT} records, got {len(df_holdout)}"
        )

    if "record_id" not in df_holdout.columns:
        raise KeyError("Missing required 'record_id' column in holdout dataset.")

    missing_features = [col for col in FEATURE_COLUMNS if col not in df_holdout.columns]
    if missing_features:
        raise KeyError(f"Missing required feature columns: {missing_features}")

    # Ensure target column is NOT in the holdout features
    if "delivery_min" in df_holdout.columns:
        raise ValueError("Target column 'delivery_min' must not be present in holdout features.")

    # 4. Extract feature matrix X preserving original ordering
    X_holdout = df_holdout[FEATURE_COLUMNS].copy()
    record_ids = df_holdout["record_id"].copy()

    # 5. Run inference through the fitted pipeline
    raw_predictions = pipeline.predict(X_holdout)

    # 6. Prediction validity guardrails
    if len(raw_predictions) != EXPECTED_RECORD_COUNT:
        raise ValueError(
            f"Prediction count ({len(raw_predictions)}) does not match record count ({EXPECTED_RECORD_COUNT})"
        )

    preds_arr = np.asarray(raw_predictions, dtype=float)
    if not np.all(np.isfinite(preds_arr)):
        raise ValueError("Model generated non-finite predictions (NaN or infinity)!")

    if not np.all(preds_arr > 0.0):
        raise ValueError("Model generated non-positive delivery time predictions!")

    # 7. Construct output DataFrame
    predictions_df = pd.DataFrame(
        {
            "record_id": record_ids,
            "prediction": np.round(preds_arr, 4),
        }
    )

    # 8. Save clean CSV without index
    output_file.parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(output_file, index=False)

    # 9. Compute output hash
    output_hash = hashlib.sha256(output_file.read_bytes()).hexdigest()

    return predictions_df, output_hash


if __name__ == "__main__":
    print("=" * 80)
    print("RUNNING FINAL HOLDOUT PREDICTION PIPELINE")
    print("=" * 80)
    preds_df, out_hash = generate_holdout_predictions()
    print(f"✓ Predictions successfully generated: {len(preds_df)} rows")
    print(f"✓ Output file: predictions/holdout_predictions.csv (SHA256: {out_hash[:16]}...)")
    print(f"✓ Range: [{preds_df['prediction'].min():.2f}, {preds_df['prediction'].max():.2f}] min")
    print(f"✓ Mean predicted delivery time: {preds_df['prediction'].mean():.2f} min")
    print(f"✓ First record: {preds_df.iloc[0]['record_id']} -> {preds_df.iloc[0]['prediction']:.2f} min")
    print(f"✓ Last record:  {preds_df.iloc[-1]['record_id']} -> {preds_df.iloc[-1]['prediction']:.2f} min")
    print("=" * 80)
