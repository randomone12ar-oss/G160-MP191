"""
Tests for Data Drift Detection and Performance Monitoring Module.

Verifies:
1. Population Stability Index (PSI) calculation accuracy and stability.
2. Zero-frequency bin smoothing and edge case handling (identical, shifted, constant, NaNs).
3. Feature-level PSI computation across all numerical features.
4. Group-level model performance evaluation (route_zone MAE and sample counts).
5. Identification of most drifted feature and worst served group.
6. End-to-end monitoring pipeline execution and report synchronization.
"""

import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import pytest
import yaml

from src.mp191.features import NUMERIC_FEATURES
from src.mp191.monitoring import (
    calculate_psi,
    compute_feature_psis,
    evaluate_group_performance,
    run_monitoring_pipeline,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DATASETS_AVAILABLE = (
    (REPO_ROOT / "data" / "raw" / "train.csv").exists()
    and (REPO_ROOT / "data" / "raw" / "later.csv").exists()
)


class DummyModel:
    """Mock model predicting constant or linear offset for deterministic testing."""

    def __init__(self, offset: float = 0.0):
        self.offset = offset

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        # Predicts constant value plus dummy offset
        return np.full(len(X), 20.0 + self.offset)


class TestCalculatePSI:
    """Unit tests for calculate_psi function."""

    def test_identical_distributions_near_zero(self):
        rng = np.random.RandomState(42)
        ref = rng.normal(loc=10.0, scale=2.0, size=1000)
        comp = ref.copy()

        result = calculate_psi(ref, comp, num_bins=10)
        assert "psi" in result
        assert result["psi"] == 0.0
        assert result["interpretation"] == "No significant drift (stable)"
        assert result["num_bins"] <= 10

    def test_similar_distributions_low_psi(self):
        rng = np.random.RandomState(42)
        ref = rng.normal(loc=10.0, scale=2.0, size=1000)
        comp = rng.normal(loc=10.0, scale=2.0, size=1000)

        result = calculate_psi(ref, comp, num_bins=10)
        assert result["psi"] < 0.10
        assert result["interpretation"] == "No significant drift (stable)"

    def test_heavily_shifted_distribution_high_psi(self):
        rng = np.random.RandomState(42)
        ref = rng.normal(loc=0.0, scale=1.0, size=1000)
        comp = rng.normal(loc=5.0, scale=1.0, size=1000)

        result = calculate_psi(ref, comp, num_bins=10)
        assert result["psi"] > 0.25
        assert result["interpretation"] == "Significant drift (action required)"

    def test_zero_frequency_smoothing(self):
        # Comparison distribution that completely misses several reference bins
        ref = np.linspace(0, 100, 1000)
        comp = np.full(300, 50.0)  # All values at 50, leaving other bins empty

        result = calculate_psi(ref, comp, num_bins=10, epsilon=1e-4)
        assert np.isfinite(result["psi"])
        assert result["psi"] > 0.0
        assert not np.isnan(result["psi"])

    def test_constant_value_array(self):
        ref = np.full(100, 5.0)
        comp = np.full(50, 5.0)

        result = calculate_psi(ref, comp)
        assert result["psi"] == 0.0
        assert np.isfinite(result["psi"])

    def test_nan_handling(self):
        ref = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        comp = np.array([1.0, 2.0, 3.0, 4.0, np.nan, 6.0, 7.0, 8.0, 9.0, 10.0])

        result = calculate_psi(ref, comp, num_bins=5)
        assert np.isfinite(result["psi"])

    def test_empty_input_raises_error(self):
        with pytest.raises(ValueError, match="must not be empty"):
            calculate_psi([], [1.0, 2.0])

    def test_invalid_strategy_raises_error(self):
        with pytest.raises(ValueError, match="Unknown binning strategy"):
            calculate_psi([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], strategy="invalid")

    def test_equal_width_strategy(self):
        ref = np.linspace(0, 100, 500)
        comp = np.linspace(0, 100, 500)

        result = calculate_psi(ref, comp, num_bins=10, strategy="equal_width")
        assert result["strategy"] == "equal_width"
        assert result["psi"] < 0.10


class TestComputeFeaturePSIs:
    """Unit tests for compute_feature_psis function."""

    def test_all_numeric_features_computed(self):
        rng = np.random.RandomState(42)
        n_ref, n_comp = 200, 100

        data_train = {f: rng.normal(20, 5, n_ref) for f in NUMERIC_FEATURES}
        data_later = {f: rng.normal(20, 5, n_comp) for f in NUMERIC_FEATURES}
        # Inject heavy shift into temp_c
        data_later["temp_c"] = rng.normal(45, 5, n_comp)

        df_train = pd.DataFrame(data_train)
        df_later = pd.DataFrame(data_later)

        psis = compute_feature_psis(df_train, df_later)
        assert set(psis.keys()) == set(NUMERIC_FEATURES)
        for feat in NUMERIC_FEATURES:
            assert "psi" in psis[feat]
            assert np.isfinite(psis[feat]["psi"])

        # temp_c should have highest PSI
        max_feat = max(psis.keys(), key=lambda f: psis[f]["psi"])
        assert max_feat == "temp_c"

    def test_missing_feature_raises_key_error(self):
        df_train = pd.DataFrame({"distance_km": [1, 2, 3]})
        df_later = pd.DataFrame({"distance_km": [1, 2, 3]})

        with pytest.raises(KeyError, match="missing from train or later dataset"):
            compute_feature_psis(df_train, df_later, features=["non_existent_feature"])


class TestEvaluateGroupPerformance:
    """Unit tests for evaluate_group_performance function."""

    def test_group_mae_and_worst_served_detection(self):
        # Create synthetic dataset with 3 route zones
        df = pd.DataFrame(
            {
                "distance_km": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "tiffins": [10, 10, 10, 10, 10, 10],
                "handovers": [1, 1, 1, 1, 1, 1],
                "wait_at_station_min": [5, 5, 5, 5, 5, 5],
                "rider_age": [30, 30, 30, 30, 30, 30],
                "temp_c": [25, 25, 25, 25, 25, 25],
                "transport": ["scooter"] * 6,
                "route_zone": ["Central", "Central", "Old City", "Old City", "Suburb", "Suburb"],
                # Actual delivery_min:
                # Central: true=40, model=20 -> abs_error = 20
                # Old City: true=22, model=20 -> abs_error = 2
                # Suburb: true=21, model=20 -> abs_error = 1
                "delivery_min": [40.0, 40.0, 22.0, 22.0, 21.0, 21.0],
            }
        )

        model = DummyModel(offset=0.0)
        results = evaluate_group_performance(model, df, group_col="route_zone")

        assert results["counts_by_group"]["Central"] == 2
        assert results["counts_by_group"]["Old City"] == 2
        assert results["counts_by_group"]["Suburb"] == 2

        assert results["mae_by_group"]["Central"] == pytest.approx(20.0, rel=1e-3)
        assert results["mae_by_group"]["Old City"] == pytest.approx(2.0, rel=1e-3)
        assert results["mae_by_group"]["Suburb"] == pytest.approx(1.0, rel=1e-3)

        assert results["worst_served_group"] == "Central"
        assert results["overall_mae"] == pytest.approx((20.0 * 2 + 2.0 * 2 + 1.0 * 2) / 6, rel=1e-3)


class TestMonitoringPipelineIntegration:
    """End-to-end integration tests using repository assets."""

    @pytest.mark.skipif(
        not RAW_DATASETS_AVAILABLE,
        reason="Requires DVC-tracked raw datasets (data/raw/train.csv and data/raw/later.csv)",
    )
    def test_run_monitoring_pipeline_real_data(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_report = Path(tmp_dir) / "test_report.json"
            tmp_findings = Path(tmp_dir) / "test_findings.yaml"

            # Create minimal findings template
            findings_content = {
                "group_id": "G160",
                "problem_id": "MP191",
                "monitoring": {
                    "psi": {},
                    "most_drifted_feature": None,
                    "mae_by_group": {},
                    "worst_served_group": None,
                    "mae_v1_on_check": None,
                    "mae_v2_on_check": None,
                    "decision": None,
                },
            }
            with open(tmp_findings, "w", encoding="utf-8") as f:
                yaml.dump(findings_content, f)

            summary = run_monitoring_pipeline(
                train_path="data/raw/train.csv",
                later_path="data/raw/later.csv",
                model_path="models/model.joblib",
                output_report_path=str(tmp_report),
                update_findings=True,
                findings_path=str(tmp_findings),
            )

            # Assert report file generated
            assert tmp_report.exists()
            with open(tmp_report, "r", encoding="utf-8") as f:
                report_data = json.load(f)

            assert report_data["most_drifted_feature"] == "temp_c"
            assert report_data["performance_monitoring"]["worst_served_group"] == "Central"
            assert report_data["psi_by_feature"]["temp_c"] > 3.0

            # Assert findings.yaml properly updated
            with open(tmp_findings, "r", encoding="utf-8") as f:
                updated_findings = yaml.safe_load(f)

            mon = updated_findings["monitoring"]
            assert mon["most_drifted_feature"] == "temp_c"
            assert mon["worst_served_group"] == "Central"
            assert set(mon["psi"].keys()) == set(NUMERIC_FEATURES)
            assert mon["mae_v1_on_check"] is None
            assert mon["mae_v2_on_check"] is None
            assert mon["decision"] is None
