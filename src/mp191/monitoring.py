"""
Data Drift Detection and Performance Monitoring Module for MP191.

Client: Kochi Dabba Relay Union
Project ID: G160 MP191

This module provides reproducible, statistically rigorous monitoring utilities:
1. Population Stability Index (PSI) calculation for numerical features across time.
2. Group-level model performance evaluation (MAE by route_zone).
3. Drift interpretation and degradation identification.
4. Export of reproducible monitoring reports and findings.yaml synchronization.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
import yaml

from src.mp191.data_cleaning import clean_dataset, verify_raw_data_hash, TRAIN_SHA256, LATER_SHA256
from src.mp191.features import NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN


DEFAULT_FEATURES = NUMERIC_FEATURES


def calculate_psi(
    reference: Union[pd.Series, np.ndarray],
    comparison: Union[pd.Series, np.ndarray],
    num_bins: int = 10,
    epsilon: float = 1e-4,
    strategy: str = "quantile",
) -> Dict[str, Any]:
    """
    Calculates the Population Stability Index (PSI) between a reference population
    (train.csv) and a comparison population (later.csv).

    Formula:
        PSI = sum((A_i - E_i) * ln(A_i / E_i))
        where E_i is expected proportion from reference, A_i is actual proportion from comparison.

    Parameters:
    - reference: Baseline data series (e.g. cleaned train.csv column).
    - comparison: New observation series (e.g. cleaned later.csv column).
    - num_bins: Number of bins (10 as prescribed in Lab P13).
    - epsilon: Small smoothing parameter to safely handle zero-frequency bins.
    - strategy: Binning strategy: 'quantile' (deciles, default) or 'equal_width'.

    Returns:
    - Dictionary with 'psi', 'interpretation', 'num_bins', 'bin_edges', 'expected_pct', 'actual_pct'.
    """
    ref_arr = np.asarray(reference, dtype=float)
    comp_arr = np.asarray(comparison, dtype=float)

    # Filter out NaNs if any
    ref_arr = ref_arr[~np.isnan(ref_arr)]
    comp_arr = comp_arr[~np.isnan(comp_arr)]

    if len(ref_arr) == 0 or len(comp_arr) == 0:
        raise ValueError("Reference and comparison series must not be empty.")

    # Determine bin edges from reference population
    if strategy == "quantile":
        quantiles = np.linspace(0, 100, num_bins + 1)
        bin_edges = np.percentile(ref_arr, quantiles)
        bin_edges = np.unique(bin_edges)
        if len(bin_edges) > 2:
            bin_edges[0] = -np.inf
            bin_edges[-1] = np.inf
        elif len(bin_edges) == 2:
            mid = (bin_edges[0] + bin_edges[1]) / 2.0
            bin_edges = np.array([-np.inf, mid, np.inf])
        else:
            bin_edges = np.array([-np.inf, bin_edges[0], np.inf])
    elif strategy == "equal_width":
        min_val, max_val = ref_arr.min(), ref_arr.max()
        if min_val == max_val:
            bin_edges = np.array([-np.inf, min_val, np.inf])
        else:
            bin_edges = np.linspace(min_val, max_val, num_bins + 1)
            bin_edges[0] = -np.inf
            bin_edges[-1] = np.inf
    else:
        raise ValueError(f"Unknown binning strategy: {strategy}. Choose 'quantile' or 'equal_width'.")

    # Discretize reference and comparison into the fixed reference bins
    ref_cut = pd.cut(ref_arr, bins=bin_edges, include_lowest=True)
    comp_cut = pd.cut(comp_arr, bins=bin_edges, include_lowest=True)

    ref_counts = pd.Series(ref_cut).value_counts(sort=False).values.astype(float)
    comp_counts = pd.Series(comp_cut).value_counts(sort=False).values.astype(float)

    # Proportion calculation with smoothing for zero-frequency bins
    ref_prop = np.where(ref_counts == 0, epsilon, ref_counts / len(ref_arr))
    comp_prop = np.where(comp_counts == 0, epsilon, comp_counts / len(comp_arr))

    # Re-normalize proportions so they sum to 1.0
    ref_prop = ref_prop / np.sum(ref_prop)
    comp_prop = comp_prop / np.sum(comp_prop)

    # Component-wise PSI: (Actual - Expected) * ln(Actual / Expected)
    psi_components = (comp_prop - ref_prop) * np.log(comp_prop / ref_prop)
    total_psi = float(np.sum(psi_components))
    total_psi = round(total_psi, 4)

    # Interpretation thresholds (standard MLOps & credit risk benchmark)
    if total_psi < 0.10:
        interpretation = "No significant drift (stable)"
    elif total_psi < 0.25:
        interpretation = "Moderate drift (slight shift)"
    else:
        interpretation = "Significant drift (action required)"

    return {
        "psi": total_psi,
        "interpretation": interpretation,
        "num_bins": len(ref_counts),
        "strategy": strategy,
        "bin_edges": [float(b) if np.isfinite(b) else str(b) for b in bin_edges],
        "ref_proportions": [round(float(p), 4) for p in ref_prop],
        "comp_proportions": [round(float(p), 4) for p in comp_prop],
    }


def compute_feature_psis(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    features: Optional[List[str]] = None,
    strategy: str = "quantile",
    epsilon: float = 1e-4,
) -> Dict[str, Dict[str, Any]]:
    """
    Computes PSI for each specified numerical feature.
    """
    if features is None:
        features = DEFAULT_FEATURES

    results = {}
    for feat in features:
        if feat not in train_df.columns or feat not in later_df.columns:
            raise KeyError(f"Feature '{feat}' missing from train or later dataset.")
        results[feat] = calculate_psi(
            reference=train_df[feat],
            comparison=later_df[feat],
            num_bins=10,
            epsilon=epsilon,
            strategy=strategy,
        )
    return results


def evaluate_group_performance(
    model: Any,
    df: pd.DataFrame,
    group_col: str = "route_zone",
    target_col: str = TARGET_COLUMN,
    feature_cols: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluates model performance overall and broken down by a categorical group (e.g. route_zone).
    """
    if feature_cols is None:
        feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    df_eval = df.copy()
    y_true = df_eval[target_col].values
    X = df_eval[feature_cols]

    y_pred = model.predict(X)
    df_eval["prediction"] = y_pred
    df_eval["abs_error"] = np.abs(y_true - y_pred)

    overall_mae = round(float(mean_absolute_error(y_true, y_pred)), 4)

    group_stats = {}
    for group_val, grp in df_eval.groupby(group_col):
        grp_mae = round(float(mean_absolute_error(grp[target_col], grp["prediction"])), 4)
        group_stats[str(group_val)] = {
            "count": int(len(grp)),
            "mae": grp_mae,
        }

    # Identify the worst-served group (highest MAE)
    worst_group = max(group_stats.keys(), key=lambda g: group_stats[g]["mae"])

    return {
        "overall_mae": overall_mae,
        "group_col": group_col,
        "mae_by_group": {g: stats["mae"] for g, stats in group_stats.items()},
        "counts_by_group": {g: stats["count"] for g, stats in group_stats.items()},
        "worst_served_group": worst_group,
    }


def run_monitoring_pipeline(
    train_path: str = "data/raw/train.csv",
    later_path: str = "data/raw/later.csv",
    model_path: str = "models/model.joblib",
    output_report_path: Optional[str] = "reports/monitoring_report.json",
    update_findings: bool = False,
    findings_path: str = "reports/findings.yaml",
) -> Dict[str, Any]:
    """
    Executes the complete Stage 4 Step 1 monitoring evaluation.
    """
    # 1. Verify data integrity
    verify_raw_data_hash(train_path, TRAIN_SHA256)
    verify_raw_data_hash(later_path, LATER_SHA256)

    # 2. Load and clean datasets
    train_raw = pd.read_csv(train_path)
    later_raw = pd.read_csv(later_path)

    train_cleaned = clean_dataset(train_raw, is_train=True)
    later_cleaned = clean_dataset(later_raw, is_train=False)

    # 3. Compute PSI for all numerical features
    psi_results = compute_feature_psis(
        train_df=train_cleaned,
        later_df=later_cleaned,
        features=NUMERIC_FEATURES,
        strategy="quantile",
    )

    # Extract single PSI floats and find the most drifted feature
    psi_summary = {feat: data["psi"] for feat, data in psi_results.items()}
    most_drifted = max(psi_summary.keys(), key=lambda f: psi_summary[f])

    # 4. Evaluate champion model performance on later.csv
    model = joblib.load(model_path)
    perf_results = evaluate_group_performance(
        model=model,
        df=later_cleaned,
        group_col="route_zone",
        target_col=TARGET_COLUMN,
    )

    monitoring_summary = {
        "reference_dataset": {
            "path": train_path,
            "rows": len(train_cleaned),
            "description": "Cleaned train.csv (Jan-Jun 2026)",
        },
        "comparison_dataset": {
            "path": later_path,
            "rows": len(later_cleaned),
            "description": "Cleaned later.csv (Jul-Aug 2026)",
        },
        "champion_model_path": model_path,
        "psi_by_feature": psi_summary,
        "psi_details": psi_results,
        "most_drifted_feature": most_drifted,
        "performance_monitoring": {
            "overall_later_mae": perf_results["overall_mae"],
            "mae_by_route_zone": perf_results["mae_by_group"],
            "counts_by_route_zone": perf_results["counts_by_group"],
            "worst_served_group": perf_results["worst_served_group"],
        },
    }

    # 5. Export JSON report if requested
    if output_report_path:
        out_path = Path(output_report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(monitoring_summary, f, indent=2)

    # 6. Update findings.yaml if requested
    if update_findings and Path(findings_path).exists():
        with open(findings_path, "r", encoding="utf-8") as f:
            findings_data = yaml.safe_load(f)

        if "monitoring" in findings_data:
            findings_data["monitoring"]["psi"] = psi_summary
            findings_data["monitoring"]["most_drifted_feature"] = most_drifted
            findings_data["monitoring"]["mae_by_group"] = perf_results["mae_by_group"]
            findings_data["monitoring"]["worst_served_group"] = perf_results["worst_served_group"]

            with open(findings_path, "w", encoding="utf-8") as f:
                yaml.dump(findings_data, f, sort_keys=False, default_flow_style=False)

    return monitoring_summary


if __name__ == "__main__":
    summary = run_monitoring_pipeline(update_findings=True)
    print("--- PSI Results ---")
    for k, v in summary["psi_by_feature"].items():
        print(f"  {k:<20}: {v:.4f}")
    print(f"\nMost drifted feature: {summary['most_drifted_feature']}")
    print(f"\nOverall later MAE: {summary['performance_monitoring']['overall_later_mae']:.4f}")
    print("\nMAE by route_zone:")
    for z, m in summary["performance_monitoring"]["mae_by_route_zone"].items():
        cnt = summary["performance_monitoring"]["counts_by_route_zone"][z]
        print(f"  {z:<15}: count={cnt}, MAE={m:.4f}")
    print(f"\nWorst served group: {summary['performance_monitoring']['worst_served_group']}")
