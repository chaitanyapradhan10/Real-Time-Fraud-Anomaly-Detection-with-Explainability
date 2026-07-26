"""
scoring_service/tests/test_scoring_service.py
----------------------------------------------
Unit tests for the scoring utilities (no live Redis/Postgres needed).
"""

import json
import pickle
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parents[2]))

from monitoring.drift_detection import detect_drift, psi_score
from scoring_service.db import fetch_metrics_window


# ─── Fixtures ─────────────────────────────────────────────────────────────────
SAMPLE_TX = {
    "tx_id": "test-001",
    "timestamp": 1_700_000_000.0,
    "tx_count": 42,
    "is_fraud_actual": 1,
    **{f"V{i}": float(i) * 0.1 for i in range(1, 29)},
    "Amount": 120.0,
}


# ─── Drift detection tests ────────────────────────────────────────────────────
class TestDriftDetection:
    def test_psi_no_drift(self):
        rng = np.random.default_rng(0)
        ref = rng.normal(0, 1, 500)
        cur = rng.normal(0, 1, 500)
        psi = psi_score(ref, cur)
        assert psi < 0.1, f"Expected no drift (PSI<0.1), got {psi:.4f}"

    def test_psi_with_drift(self):
        rng = np.random.default_rng(0)
        ref = rng.normal(0.05, 0.05, 500)   # fraud score distribution at baseline
        cur = rng.normal(0.30, 0.1, 500)    # shifted after concept drift
        psi = psi_score(ref, cur)
        assert psi > 0.2, f"Expected significant drift (PSI>0.2), got {psi:.4f}"

    def test_detect_drift_returns_false_on_stable(self):
        rng = np.random.default_rng(1)
        scores = rng.beta(1, 20, 500).tolist()
        flag, summary = detect_drift(scores, scores)
        assert not flag, "Stable scores should not trigger drift"

    def test_detect_drift_returns_true_on_shift(self):
        rng = np.random.default_rng(2)
        ref = rng.beta(1, 20, 500).tolist()
        cur = rng.beta(5, 5, 500).tolist()   # heavily shifted
        flag, summary = detect_drift(ref, cur)
        assert flag, "Shifted distribution should trigger drift"

    def test_psi_empty_arrays(self):
        psi = psi_score(np.array([]), np.array([]))
        assert psi == 0.0

    def test_detect_drift_no_enough_data(self):
        # Less than 50 samples → skip PSI, no drift declared
        flag, summary = detect_drift([0.01, 0.02], [0.5, 0.6])
        assert summary["score_psi"] is None


# ─── SHAP explainer tests (mocked model) ─────────────────────────────────────
class TestSHAPExplainer:
    def test_explain_returns_top_features(self, tmp_path):
        """Verify explain() returns the expected structure without a real model."""
        from scoring_service.shap_explainer import SHAPExplainer

        # Build a mock XGBoost-like model bundle
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.1, 0.9]])

        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        scaler.mean_ = np.zeros(29)
        scaler.scale_ = np.ones(29)
        scaler.n_features_in_ = 29

        bundle = {
            "model": mock_model,
            "scaler": scaler,
            "features": [f"V{i}" for i in range(1, 29)] + ["Amount"],
            "threshold": 0.5,
            "model_type": "xgboost",
        }
        pkl_path = tmp_path / "xgboost_model.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(bundle, f)

        # Mock SHAP TreeExplainer
        with patch("shap.TreeExplainer") as MockExplainer:
            mock_exp_instance = MagicMock()
            mock_exp_instance.shap_values.return_value = [np.random.rand(29)]
            mock_exp_instance.expected_value = 0.05
            MockExplainer.return_value = mock_exp_instance

            explainer = SHAPExplainer(str(pkl_path), model_type="xgboost")
            result = explainer.explain(SAMPLE_TX)

        assert "top_features" in result
        assert len(result["top_features"]) <= 5
        for feat_info in result["top_features"]:
            assert "feature" in feat_info
            assert "shap_value" in feat_info
            assert "direction" in feat_info

    def test_score_returns_float_in_range(self, tmp_path):
        from scoring_service.shap_explainer import SHAPExplainer

        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.3, 0.7]])

        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        scaler.mean_ = np.zeros(29)
        scaler.scale_ = np.ones(29)
        scaler.n_features_in_ = 29

        bundle = {
            "model": mock_model,
            "scaler": scaler,
            "features": [f"V{i}" for i in range(1, 29)] + ["Amount"],
            "threshold": 0.5,
            "model_type": "xgboost",
        }
        pkl_path = tmp_path / "xgb.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(bundle, f)

        with patch("shap.TreeExplainer"):
            explainer = SHAPExplainer(str(pkl_path), model_type="xgboost")
            score = explainer.score(SAMPLE_TX)

        assert 0.0 <= score <= 1.0, f"Score out of range: {score}"
