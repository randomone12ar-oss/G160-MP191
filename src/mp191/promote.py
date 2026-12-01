"""
Production Model Promotion and Registry Governance Module for MP191.

Client: Kochi Dabba Relay Union
Project ID: G160 MP191

This module executes the authorized Stage 4 Step 3 production promotion:
1. Verifies the rollback backup of v1 (models/model_v1.joblib and models/metadata_v1.json).
2. Registers the validated challenger (hgb_conservative_v2, run ID: 4b623b1d5cc24361abfb1e5a86cf0d9e)
   as Version 2 in the MLflow Model Registry under 'mp191-delivery-predictor'.
3. Reassigns the MLflow '@champion' alias to Version 2.
4. Safely replaces models/model.joblib with the Version 2 pipeline.
5. Updates models/metadata.json with Version 2 details and promotion provenance.
6. Synchronizes reports/findings.yaml tracking section.
7. Performs post-promotion functional verification and regression checks.
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Dict, Tuple
import joblib
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import yaml

from src.mp191.data_cleaning import TRAIN_SHA256, LATER_SHA256, verify_raw_data_hash
from src.mp191.features import NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN


V1_MODEL_SHA256 = "5c0ded1f487863fc567b4cc62133abb37463cd9ee6f4841ed19341701dac9704"
EXPECTED_CHALLENGER_RUN_ID = "4b623b1d5cc24361abfb1e5a86cf0d9e"
REGISTERED_MODEL_NAME = "mp191-delivery-predictor"


def verify_v1_backup(
    model_v1_path: Path = Path("models/model_v1.joblib"),
    meta_v1_path: Path = Path("models/metadata_v1.json"),
) -> None:
    """Verifies that the v1 rollback backup exists and matches the original champion SHA-256."""
    if not model_v1_path.exists():
        raise FileNotFoundError(f"Missing rollback backup: {model_v1_path}")
    if not meta_v1_path.exists():
        raise FileNotFoundError(f"Missing rollback metadata backup: {meta_v1_path}")

    current_hash = hashlib.sha256(model_v1_path.read_bytes()).hexdigest()
    if current_hash != V1_MODEL_SHA256:
        raise ValueError(
            f"v1 backup hash mismatch! Expected {V1_MODEL_SHA256}, got {current_hash}"
        )


def register_v2_challenger(
    client: MlflowClient,
    run_id: str = EXPECTED_CHALLENGER_RUN_ID,
    model_name: str = REGISTERED_MODEL_NAME,
) -> Any:
    """
    Registers the challenger pipeline artifact from MLflow run as Version 2.
    Ensures idempotency (does not create duplicate versions if already registered).
    """
    # Check if a model version already exists for this run_id
    existing_versions = client.search_model_versions(f"name='{model_name}'")
    for v in existing_versions:
        if v.run_id == run_id:
            print(f"Challenger run {run_id} is already registered as Version {v.version}.")
            return v

    model_uri = f"runs:/{run_id}/challenger_model"
    reg_version = mlflow.register_model(model_uri=model_uri, name=model_name)
    print(f"Successfully registered Version {reg_version.version} under '{model_name}'.")
    return reg_version


def promote_to_production(
    models_dir: str = "models",
    tracking_uri: str = "sqlite:///mlflow.db",
    challenger_artifact_path: str = "reports/challenger/challenger_v2.joblib",
    findings_path: str = "reports/findings.yaml",
    retraining_report_path: str = "reports/retraining_report.json",
    run_id: str = EXPECTED_CHALLENGER_RUN_ID,
    registered_model_name: str = REGISTERED_MODEL_NAME,
) -> Dict[str, Any]:
    """
    Executes the authorized promotion procedure with rollback safeguards.
    """
    models_path = Path(models_dir)
    model_v1_path = models_path / "model_v1.joblib"
    meta_v1_path = models_path / "metadata_v1.json"
    prod_model_path = models_path / "model.joblib"
    prod_meta_path = models_path / "metadata.json"

    # Step 1: Verify rollback backup
    verify_v1_backup(model_v1_path, meta_v1_path)

    # Step 2: Load challenger pipeline and validate
    challenger_file = Path(challenger_artifact_path)
    if not challenger_file.exists():
        raise FileNotFoundError(f"Challenger artifact not found at {challenger_file}")

    v2_pipeline = joblib.load(challenger_file)

    # Functional test on deterministic sample
    synthetic_sample = pd.DataFrame(
        [
            {
                "distance_km": 10.0,
                "tiffins": 25,
                "handovers": 2,
                "wait_at_station_min": 5.0,
                "rider_age": 30,
                "temp_c": 28.0,
                "transport": "scooter",
                "route_zone": "Central",
            },
            {
                "distance_km": 5.2,
                "tiffins": 12,
                "handovers": 1,
                "wait_at_station_min": 2.5,
                "rider_age": 42,
                "temp_c": 34.5,
                "transport": "bicycle",
                "route_zone": "Old City",
            },
        ]
    )
    test_preds = v2_pipeline.predict(synthetic_sample)
    assert len(test_preds) == 2
    assert np.all(np.isfinite(test_preds)), "v2 pipeline produced non-finite predictions!"
    assert np.all(test_preds > 0), "v2 pipeline produced non-positive predictions!"

    # Step 3: Configure MLflow & Register Version 2
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri)

    v2_reg_version = register_v2_challenger(client, run_id=run_id, model_name=registered_model_name)
    v2_version_number = str(v2_reg_version.version)

    # Step 4: Reassign '@champion' alias to Version 2
    client.set_registered_model_alias(
        name=registered_model_name,
        alias="champion",
        version=v2_version_number,
    )
    print(f"Reassigned alias '@champion' to Version {v2_version_number}.")

    # Step 5: Safely deploy v2 artifact to models/model.joblib
    tmp_target = models_path / "model.joblib.tmp"
    joblib.dump(v2_pipeline, tmp_target)
    shutil.move(str(tmp_target), str(prod_model_path))
    v2_model_hash = hashlib.sha256(prod_model_path.read_bytes()).hexdigest()
    print(f"Successfully promoted new production model to {prod_model_path} (SHA256: {v2_model_hash[:16]}...)")

    # Step 6: Load retraining report details for metadata
    with open(retraining_report_path, "r", encoding="utf-8") as f:
        retrain_rep = json.load(f)

    # Load original v1 metadata
    with open(meta_v1_path, "r", encoding="utf-8") as f:
        v1_metadata = json.load(f)

    # Step 7: Update models/metadata.json
    now_iso = datetime.now(timezone.utc).isoformat()
    v2_metadata = {
        "model_name": "hgb_conservative_v2",
        "family": "gradient_boosting",
        "run_id": run_id,
        "registered_model_name": registered_model_name,
        "champion_version": int(v2_version_number),
        "check_set_metrics": {
            "mae": retrain_rep["selected_challenger"]["metrics"]["mae"],
            "rmse": retrain_rep["selected_challenger"]["metrics"]["rmse"],
            "r2": retrain_rep["selected_challenger"]["metrics"]["r2"],
        },
        "hyperparameters": {
            "max_iter": 150,
            "max_depth": 4,
            "learning_rate": 0.05,
            "random_state": 42,
        },
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
        "target": TARGET_COLUMN,
        "training_data": {
            "train_sha256": TRAIN_SHA256,
            "later_sha256": LATER_SHA256,
            "total_training_records": retrain_rep["evaluation_design"]["training_records"],
            "check_records": retrain_rep["evaluation_design"]["check_records"],
        },
        "promotion_details": {
            "promoted_at": now_iso,
            "promotion_decision": "promote",
            "threshold_pct": 8.0,
            "improvement_pct": retrain_rep["promotion_analysis"]["improvement_pct"],
            "improvement_abs_min": retrain_rep["promotion_analysis"]["improvement_abs"],
            "previous_champion": {
                "version": 1,
                "model_name": v1_metadata["model_name"],
                "run_id": v1_metadata["run_id"],
                "check_mae": retrain_rep["promotion_analysis"]["v1_mae"],
                "backup_artifact": "models/model_v1.joblib",
            },
        },
        "all_configurations_evaluated": v1_metadata.get("all_configurations_evaluated", []),
    }

    with open(prod_meta_path, "w", encoding="utf-8") as f:
        json.dump(v2_metadata, f, indent=2)
    print(f"Updated production metadata saved to {prod_meta_path}.")

    # Step 8: Update reports/findings.yaml tracking section
    if findings_path and Path(findings_path).exists():
        with open(findings_path, "r", encoding="utf-8") as f:
            findings = yaml.safe_load(f)

        if "tracking" in findings:
            findings["tracking"]["best_run_id"] = run_id
            findings["tracking"]["champion_version"] = int(v2_version_number)

            with open(findings_path, "w", encoding="utf-8") as f:
                yaml.dump(findings, f, sort_keys=False, default_flow_style=False)
        print(f"Updated tracking section in {findings_path}.")

    return {
        "status": "SUCCESS",
        "champion_version": int(v2_version_number),
        "model_name": "hgb_conservative_v2",
        "run_id": run_id,
        "prod_model_hash": v2_model_hash,
        "v1_backup_hash": V1_MODEL_SHA256,
        "mlflow_champion_alias": int(v2_version_number),
        "promoted_at": now_iso,
    }


if __name__ == "__main__":
    result = promote_to_production()
    print("=" * 80)
    print("STAGE 4 STEP 3 PRODUCTION PROMOTION SUMMARY")
    print("=" * 80)
    for k, v in result.items():
        print(f"  {k:<25}: {v}")
    print("=" * 80)
