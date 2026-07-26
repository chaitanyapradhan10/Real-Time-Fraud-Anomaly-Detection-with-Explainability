"""
scoring_service/shap_explainer.py
-----------------------------------
Wraps XGBoost and Isolation Forest models with SHAP explainers.
Exposes a clean explain(row_dict) → top-N feature contributions API.
"""

import logging
import os
import pickle
from pathlib import Path

import numpy as np
import shap

log = logging.getLogger(__name__)

FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TOP_N = 5  # number of features to surface in explanations


class SHAPExplainer:
    """
    Loads the saved model bundle and builds a SHAP explainer.
    - XGBoost  → TreeExplainer (fast, exact)
    - Isolation Forest → uses decision_function scores + a lightweight
      linear-approximation via KernelExplainer on a small background set.
    """

    def __init__(self, model_path: str, model_type: str = "xgboost"):
        self.model_type = model_type.lower()
        self.bundle = self._load_bundle(model_path)
        self.model = self.bundle["model"]
        self.scaler = self.bundle["scaler"]
        self.features = self.bundle.get("features", FEATURE_COLS)
        self.threshold = self.bundle.get("threshold", 0.5)
        self.explainer = None
        self._build_explainer()

    def _load_bundle(self, path: str) -> dict:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model not found at {path}. "
                "Run `python models/train_xgboost.py` first."
            )
        with open(path, "rb") as f:
            bundle = pickle.load(f)
        log.info("Loaded model bundle from %s", path)
        return bundle

    def _build_explainer(self):
        if self.model_type == "xgboost":
            self.explainer = shap.TreeExplainer(self.model)
            log.info("Built TreeExplainer for XGBoost.")
        else:
            # For Isolation Forest, we use a wrapper that returns anomaly scores
            def _if_predict(X):
                return -self.model.score_samples(X)  # higher = more anomalous

            # Use a tiny background dataset (zeros) for speed
            background = np.zeros((1, len(self.features)))
            self.explainer = shap.KernelExplainer(_if_predict, background)
            log.info("Built KernelExplainer for Isolation Forest.")

    def _preprocess(self, row: dict) -> np.ndarray:
        """Extract and scale a feature vector from a raw transaction dict."""
        vec = np.array([float(row.get(f, 0.0)) for f in self.features]).reshape(1, -1)
        return self.scaler.transform(vec)

    def score(self, row: dict) -> float:
        """
        Return a [0, 1] fraud probability / anomaly score for the transaction.
        """
        X = self._preprocess(row)
        if self.model_type == "xgboost":
            return float(self.model.predict_proba(X)[0, 1])
        else:
            # Isolation Forest: score_samples returns values ≤ 0; normalise to [0, 1]
            raw = self.model.score_samples(X)[0]  # ≤ 0
            # Heuristic normalisation: typical range is [-0.5, 0.1]
            normalised = max(0.0, min(1.0, (-raw) / 0.5))
            return float(normalised)

    def is_fraud(self, score: float) -> bool:
        return score >= self.threshold

    def explain(self, row: dict) -> dict:
        """
        Compute SHAP values for a single transaction.
        Returns dict with:
          - 'top_features': list of {feature, shap_value, direction}
          - 'base_value': SHAP base (expected) value
          - 'shap_raw': full list of (feature, shap_value) pairs
        """
        X = self._preprocess(row)
        try:
            if self.model_type == "xgboost":
                shap_vals = self.explainer.shap_values(X)[0]  # shape: (n_features,)
                base_value = float(self.explainer.expected_value)
            else:
                shap_vals = self.explainer.shap_values(X, nsamples=50)[0]
                base_value = float(self.explainer.expected_value)
        except Exception as exc:
            log.warning("SHAP computation failed: %s", exc)
            return {}

        pairs = sorted(
            zip(self.features, shap_vals),
            key=lambda x: abs(x[1]),
            reverse=True,
        )
        top = [
            {
                "feature": feat,
                "shap_value": round(float(val), 4),
                "direction": "↑ fraud" if val > 0 else "↓ fraud",
            }
            for feat, val in pairs[:TOP_N]
        ]
        return {
            "top_features": top,
            "base_value": round(base_value, 4),
            "shap_raw": {feat: round(float(val), 4) for feat, val in pairs},
        }
