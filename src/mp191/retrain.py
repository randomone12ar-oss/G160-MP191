"""
Model Retraining and Challenger Evaluation Module for MP191.

Client: Kochi Dabba Relay Union
Project ID: G160 MP191

This module implements the Stage 4 Step 2 challenger model training and evaluation:
1. Deterministic chronological 70/30 split on later.csv (sorted by date and record_id).
2. Construction of the augmented training set: cleaned train.csv (1,000) + first 70% of later.csv (210) = 1,210 rows.
3. Common check set: final 30% of later.csv (90 rows).
4. Evaluation of existing v1 champion on the check set.
5. Training and evaluation of challenger v2 candidates exclusively on the 1,210 training rows.
6. Promotion decision rule computation (8% MAE threshold).
7. Separate artifact persistence (v1 champion and MLflow @champion alias remain strictly untouched).
8. Generation of reports/retraining_report.json and synchronization of reports/findings.yaml.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
import yaml

from src.mp191.data_cleaning import (
    clean_dataset,
    verify_raw_data_hash,
    TRAIN_SHA256,
    LATER_SHA256,
)
from src.mp191.evaluate import evaluate_regression
from src.mp191.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
    get_feature_target_matrices,
)


def prepare_retraining_data(
    train_path: str = "data/raw/train.csv",
    later_path: str = "data/raw/later.csv",
    split_ratio: float = 0.70,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads, cleans, and chronologically splits datasets for challenger retraining.

    Returns:
    - combined_train (pd.DataFrame): 1,210 records (1,000 from train + 210 from later 70%).
    - later_check (pd.DataFrame): 90 records (last 30% of later.csv).
    - later_train (pd.DataFrame): 210 records (first 70% of later.csv).
    """
    # 1. Verify raw data integrity
    verify_raw_data_hash(train_path, TRAIN_SHA256)
    verify_raw_data_hash(later_path, LATER_SHA256)

    # 2. Clean datasets
    train_raw = pd.read_csv(train_path)
    later_raw = pd.read_csv(later_path)

    train_clean = clean_dataset(train_raw, is_train=True)
    later_clean = clean_dataset(later_raw, is_train=False)

    # 3. Deterministic chronological sort of later.csv
    later_sorted = later_clean.sort_values(
        by=["date", "record_id"], kind="stable"
    ).reset_index(drop=True)

    # 4. Chronological 70/30 split
    n_later = len(later_sorted)
    n_train_later = int(n_later * split_ratio)
    n_check_later = n_later - n_train_later

    later_train = later_sorted.iloc[:n_train_later].copy().reset_index(drop=True)
    later_check = later_sorted.iloc[n_train_later:].copy().reset_index(drop=True)

    # 5. Assertions for integrity
    assert len(later_train) == 210, f"Expected 210 training rows from later.csv, got {len(later_train)}"
    assert len(later_check) == 90, f"Expected 90 check rows from later.csv, got {len(later_check)}"

    train_ids = set(later_train["record_id"])
    check_ids = set(later_check["record_id"])
    overlap = train_ids.intersection(check_ids)
    assert len(overlap) == 0, f"Detected {len(overlap)} overlapping record IDs between train and check!"

    assert later_train["date"].max() <= later_check["date"].min(), (
        f"Chronological ordering violated: train max date ({later_train['date'].max()}) "
        f"> check min date ({later_check['date'].min()})"
    )

    # 6. Combined training dataset: 1,000 train + 210 later = 1,210 rows
    combined_train = pd.concat([train_clean, later_train], ignore_index=True)
    assert len(combined_train) == 1210, f"Expected 1,210 combined train rows, got {len(combined_train)}"

    combined_ids = set(combined_train["record_id"])
    overlap_combined = combined_ids.intersection(check_ids)
    assert len(overlap_combined) == 0, f"Overlap between combined train and check set: {overlap_combined}"

    return combined_train, later_check, later_train


def get_challenger_candidates(random_seed: int = 42) -> Dict[str, Dict[str, Any]]:
    """
    Defines the challenger candidate model configurations for retraining.
    Includes Ridge (matching v1 architecture) and Gradient Boosting / Forest models.
    """
    return {
        "ridge_retrained_v2": {
            "family": "linear",
            "model": Ridge(alpha=1.0, random_state=random_seed),
            "description": "Ridge Regression (alpha=1.0) retrained on augmented data (matching v1 architecture)",
            "params": {"alpha": 1.0, "fit_intercept": True},
        },
        "hgb_conservative_v2": {
            "family": "gradient_boosting",
            "model": HistGradientBoostingRegressor(
                max_iter=150,
                max_depth=4,
                learning_rate=0.05,
                random_state=random_seed,
            ),
            "description": "HistGradientBoosting (conservative: max_depth=4, lr=0.05, 150 trees)",
            "params": {"max_iter": 150, "max_depth": 4, "learning_rate": 0.05},
        },
        "hgb_baseline_v2": {
            "family": "gradient_boosting",
            "model": HistGradientBoostingRegressor(
                max_iter=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=random_seed,
            ),
            "description": "HistGradientBoosting (baseline: max_depth=6, lr=0.1, 100 trees)",
            "params": {"max_iter": 100, "max_depth": 6, "learning_rate": 0.1},
        },
        "linear_ols_v2": {
            "family": "linear",
            "model": LinearRegression(),
            "description": "Ordinary Least Squares Linear Regression retrained",
            "params": {"fit_intercept": True},
        },
    }


def calculate_promotion_decision(
    v1_mae: float,
    v2_mae: float,
    threshold_pct: float = 8.0,
) -> Dict[str, Any]:
    """
    Computes absolute and percentage MAE improvement and determines promotion decision.

    Formula:
        improvement_pct = ((v1_mae - v2_mae) / v1_mae) * 100
        decision = 'promote' if improvement_pct >= threshold_pct else 'keep'
    """
    diff = v1_mae - v2_mae
    improvement_abs = round(float(diff), 4)
    improvement_pct = round(float((diff / v1_mae) * 100.0), 4)
    decision = "promote" if improvement_pct >= threshold_pct else "keep"

    return {
        "v1_mae": round(float(v1_mae), 4),
        "v2_mae": round(float(v2_mae), 4),
        "improvement_abs": improvement_abs,
        "improvement_pct": improvement_pct,
        "threshold_pct": threshold_pct,
        "decision": decision,
    }


def run_challenger_evaluation(
    train_path: str = "data/raw/train.csv",
    later_path: str = "data/raw/later.csv",
    v1_model_path: str = "models/model.joblib",
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment_name: str = "mp191-tiffin-delivery",
    output_report_path: Optional[str] = "reports/retraining_report.json",
    findings_path: Optional[str] = "reports/findings.yaml",
    challenger_artifact_dir: str = "reports/challenger",
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Executes the complete Stage 4 Step 2 challenger training and evaluation.

    SAFEGUARDS ENFORCED:
    - Does NOT modify or overwrite models/model.joblib.
    - Does NOT modify models/metadata.json.
    - Does NOT change MLflow @champion alias.
    - Does NOT promote challenger to production.
    """
    # 1. Prepare data splits
    combined_train, later_check, later_train = prepare_retraining_data(
        train_path=train_path,
        later_path=later_path,
        split_ratio=0.70,
    )

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train = combined_train[feature_cols]
    y_train = combined_train[TARGET_COLUMN].values

    X_check = later_check[feature_cols]
    y_check = later_check[TARGET_COLUMN].values

    # 2. Evaluate existing v1 champion on the common check set
    v1_pipeline = joblib.load(v1_model_path)
    v1_preds = v1_pipeline.predict(X_check)
    v1_metrics = evaluate_regression(y_check, v1_preds)

    # 3. Configure MLflow for challenger experiment logging
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    challenger_candidates = get_challenger_candidates(random_seed=random_seed)
    candidate_results = {}
    best_challenger_name = None
    lowest_check_mae = float("inf")
    best_challenger_pipeline = None
    best_challenger_run_id = None
    best_challenger_metrics = None

    for cand_name, cand in challenger_candidates.items():
        with mlflow.start_run(run_name=f"challenger_{cand_name}") as run:
            run_id = run.info.run_id

            # Build fresh leak-free pipeline
            preprocessor = build_preprocessor()
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("regressor", cand["model"]),
                ]
            )

            # Fit strictly on the 1,210 training records
            pipeline.fit(X_train, y_train)

            # Evaluate on the 90 check records
            train_preds = pipeline.predict(X_train)
            check_preds = pipeline.predict(X_check)

            train_metrics = evaluate_regression(y_train, train_preds)
            check_metrics = evaluate_regression(y_check, check_preds)

            # Compute improvement over v1
            promo_stats = calculate_promotion_decision(
                v1_mae=v1_metrics["mae"],
                v2_mae=check_metrics["mae"],
                threshold_pct=8.0,
            )

            # Log parameters
            mlflow.log_param("data_train_sha256", TRAIN_SHA256)
            mlflow.log_param("data_later_sha256", LATER_SHA256)
            mlflow.log_param("model_family", cand["family"])
            mlflow.log_param("challenger_candidate", cand_name)
            mlflow.log_param("train_samples", len(X_train))
            mlflow.log_param("check_samples", len(X_check))
            for p_k, p_v in cand["params"].items():
                mlflow.log_param(p_k, p_v)

            # Log metrics
            mlflow.log_metric("check_mae", check_metrics["mae"])
            mlflow.log_metric("check_rmse", check_metrics["rmse"])
            mlflow.log_metric("check_r2", check_metrics["r2"])
            mlflow.log_metric("train_mae", train_metrics["mae"])
            mlflow.log_metric("v1_mae_on_check", v1_metrics["mae"])
            mlflow.log_metric("improvement_pct", promo_stats["improvement_pct"])

            # Log model artifact to MLflow run
            mlflow.sklearn.log_model(
                pipeline,
                artifact_path="challenger_model",
                serialization_format="cloudpickle",
            )

            cand_summary = {
                "run_id": run_id,
                "family": cand["family"],
                "description": cand["description"],
                "check_metrics": check_metrics,
                "train_metrics": train_metrics,
                "improvement_abs": promo_stats["improvement_abs"],
                "improvement_pct": promo_stats["improvement_pct"],
                "satisfies_8pct_threshold": bool(promo_stats["decision"] == "promote"),
            }
            candidate_results[cand_name] = cand_summary

            if check_metrics["mae"] < lowest_check_mae:
                lowest_check_mae = check_metrics["mae"]
                best_challenger_name = cand_name
                best_challenger_pipeline = pipeline
                best_challenger_run_id = run_id
                best_challenger_metrics = check_metrics

    # 4. Final promotion calculation for the best challenger
    final_promotion = calculate_promotion_decision(
        v1_mae=v1_metrics["mae"],
        v2_mae=best_challenger_metrics["mae"],
        threshold_pct=8.0,
    )

    # 5. Save challenger model artifact separately (DO NOT overwrite models/model.joblib)
    challenger_dir_path = Path(challenger_artifact_dir)
    challenger_dir_path.mkdir(parents=True, exist_ok=True)
    challenger_artifact_file = challenger_dir_path / "challenger_v2.joblib"
    joblib.dump(best_challenger_pipeline, challenger_artifact_file)

    retraining_summary = {
        "evaluation_design": {
            "training_records": len(X_train),
            "check_records": len(X_check),
            "train_date_range": {
                "start": str(combined_train["date"].min()),
                "end": str(combined_train["date"].max()),
            },
            "check_date_range": {
                "start": str(later_check["date"].min()),
                "end": str(later_check["date"].max()),
            },
            "split_boundary": {
                "train_later_rows": len(later_train),
                "check_later_rows": len(later_check),
                "split_ratio": 0.70,
            },
        },
        "v1_champion_on_check": {
            "model_path": v1_model_path,
            "metrics": v1_metrics,
        },
        "challenger_candidates_evaluated": candidate_results,
        "selected_challenger": {
            "name": best_challenger_name,
            "run_id": best_challenger_run_id,
            "metrics": best_challenger_metrics,
            "artifact_path": str(challenger_artifact_file),
        },
        "promotion_analysis": final_promotion,
        "safeguards": {
            "champion_overwritten": False,
            "registry_version_updated": False,
            "champion_alias_updated": False,
            "notes": "Evaluation complete; production promotion deferred for independent review.",
        },
    }

    # 6. Export report if requested
    if output_report_path:
        out_path = Path(output_report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(retraining_summary, f, indent=2)

    # 7. Update reports/findings.yaml with check evaluation results
    if findings_path and Path(findings_path).exists():
        with open(findings_path, "r", encoding="utf-8") as f:
            findings_data = yaml.safe_load(f)

        if "monitoring" in findings_data:
            findings_data["monitoring"]["mae_v1_on_check"] = final_promotion["v1_mae"]
            findings_data["monitoring"]["mae_v2_on_check"] = final_promotion["v2_mae"]
            findings_data["monitoring"]["decision"] = final_promotion["decision"]

            with open(findings_path, "w", encoding="utf-8") as f:
                yaml.dump(findings_data, f, sort_keys=False, default_flow_style=False)

    return retraining_summary


if __name__ == "__main__":
    summary = run_challenger_evaluation()
    print("=" * 80)
    print("STAGE 4 STEP 2 CHALLENGER EVALUATION SUMMARY")
    print("=" * 80)
    v1 = summary["v1_champion_on_check"]["metrics"]
    print(f"v1 Champion on check set (90 rows): MAE={v1['mae']:.4f}, RMSE={v1['rmse']:.4f}, R²={v1['r2']:.4f}")
    print("-" * 80)
    for c_name, c_data in summary["challenger_candidates_evaluated"].items():
        m = c_data["check_metrics"]
        print(
            f"Challenger [{c_name:<20}] | MAE: {m['mae']:.4f} min | "
            f"RMSE: {m['rmse']:.4f} min | R²: {m['r2']:.4f} | "
            f"Improvement: {c_data['improvement_pct']:+.2f}% | "
            f"Promote? {c_data['satisfies_8pct_threshold']}"
        )
    print("-" * 80)
    sel = summary["selected_challenger"]
    promo = summary["promotion_analysis"]
    print(f"Selected Challenger: {sel['name']} (Run ID: {sel['run_id']})")
    print(f"MAE Improvement:     {promo['improvement_abs']:.4f} min ({promo['improvement_pct']:.2f}%)")
    print(f"Promotion Decision:  {promo['decision'].upper()} (Threshold >= {promo['threshold_pct']}%)")
    print("=" * 80)
