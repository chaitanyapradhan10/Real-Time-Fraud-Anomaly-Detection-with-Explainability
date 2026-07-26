"""
monitoring/drift_detection.py
------------------------------
Feature and model-score drift detection using KS-test and PSI.

Provides:
  - ks_test_features(reference_df, current_df)  -> dict of p-values
  - psi_score(reference, current)               -> PSI float
  - detect_drift(db_reference, db_current)      -> (bool, summary_dict)

Can also be run as a standalone smoke-test:
    python monitoring/drift_detection.py --smoke-test
"""

import argparse
import logging
import os
import sys

import numpy as np
from scipy import stats

log = logging.getLogger(__name__)

FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount"]

# PSI thresholds (standard industry values)
PSI_NO_DRIFT = 0.1
PSI_MODERATE = 0.2        # > this → significant drift
KS_P_THRESHOLD = 0.05     # KS p-value below this → drift detected

# Number of buckets for PSI calculation
PSI_BINS = 10


def ks_test_features(reference: dict, current: dict) -> dict[str, float]:
    """
    Compute KS-test p-values for each feature between reference and current windows.

    Parameters
    ----------
    reference : dict mapping feature_name -> list[float]
    current   : dict mapping feature_name -> list[float]

    Returns
    -------
    dict mapping feature_name -> p_value  (lower = more drift)
    """
    results = {}
    for feat in FEATURE_COLS:
        ref_vals = reference.get(feat, [])
        cur_vals = current.get(feat, [])
        if len(ref_vals) < 30 or len(cur_vals) < 30:
            continue  # not enough data for meaningful test
        stat, p_value = stats.ks_2samp(ref_vals, cur_vals)
        results[feat] = round(float(p_value), 6)
    return results


def psi_score(reference: np.ndarray, current: np.ndarray, n_bins: int = PSI_BINS) -> float:
    """
    Population Stability Index for a single distribution (e.g., model scores).

    PSI < 0.1  → No significant change
    PSI < 0.2  → Moderate change
    PSI >= 0.2 → Significant shift

    Parameters
    ----------
    reference : 1-D array of floats (training / baseline window)
    current   : 1-D array of floats (recent window)

    Returns
    -------
    float PSI value
    """
    if len(reference) == 0 or len(current) == 0:
        return 0.0

    # Create bins from reference distribution
    min_val = min(reference.min(), current.min())
    max_val = max(reference.max(), current.max())
    bins = np.linspace(min_val, max_val, n_bins + 1)
    bins[0] -= 1e-6   # include minimum
    bins[-1] += 1e-6  # include maximum

    ref_counts, _ = np.histogram(reference, bins=bins)
    cur_counts, _ = np.histogram(current, bins=bins)

    # Avoid division by zero / log(0)
    ref_pct = np.maximum(ref_counts / len(reference), 1e-6)
    cur_pct = np.maximum(cur_counts / len(current), 1e-6)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(round(psi, 6))


def detect_drift(
    reference_scores: list[float],
    current_scores: list[float],
    reference_features: dict | None = None,
    current_features: dict | None = None,
) -> tuple[bool, dict]:
    """
    Run all drift checks and return an overall verdict.

    Parameters
    ----------
    reference_scores : model fraud scores from training / early window
    current_scores   : model fraud scores from recent window
    reference_features : optional dict feature->list[float] for KS tests
    current_features   : optional dict feature->list[float] for KS tests

    Returns
    -------
    (drift_detected: bool, summary: dict)
    """
    summary = {
        "score_psi": None,
        "ks_drifted_features": [],
        "ks_p_values": {},
        "drift_detected": False,
        "reason": [],
    }

    if len(reference_scores) >= 50 and len(current_scores) >= 50:
        ref_arr = np.array(reference_scores)
        cur_arr = np.array(current_scores)
        psi = psi_score(ref_arr, cur_arr)
        summary["score_psi"] = psi
        if psi >= PSI_MODERATE:
            summary["drift_detected"] = True
            summary["reason"].append(f"Score PSI={psi:.4f} >= {PSI_MODERATE}")

    if reference_features and current_features:
        ks_results = ks_test_features(reference_features, current_features)
        summary["ks_p_values"] = ks_results
        drifted = [f for f, p in ks_results.items() if p < KS_P_THRESHOLD]
        summary["ks_drifted_features"] = drifted
        if drifted:
            summary["drift_detected"] = True
            summary["reason"].append(
                f"KS drift detected in {len(drifted)} features: {drifted[:5]}"
            )

    return summary["drift_detected"], summary


# ─── Standalone smoke test ────────────────────────────────────────────────────
def _smoke_test():
    """
    Generate two artificial distributions (one drifted) and verify detection.
    """
    rng = np.random.default_rng(42)

    # Reference: scores centred at 0.05 (low fraud rate, model working well)
    ref_scores = rng.beta(1, 20, size=500).tolist()

    # Current (drifted): scores shifted higher — model flags more transactions
    cur_scores = rng.beta(3, 10, size=500).tolist()

    psi = psi_score(np.array(ref_scores), np.array(cur_scores))
    print(f"\nSmoke Test 1 - Score Distribution PSI")
    print(f"  Reference mean: {np.mean(ref_scores):.4f}")
    print(f"  Current   mean: {np.mean(cur_scores):.4f}")
    print(f"  PSI: {psi:.4f} (expected > {PSI_MODERATE})")
    assert psi > PSI_MODERATE, f"Expected drift (PSI>{PSI_MODERATE}), got {psi}"
    print("  [OK] PSI drift correctly detected.\n")

    # KS test on features
    ref_feats = {f: rng.normal(0, 1, 300).tolist() for f in FEATURE_COLS[:4]}
    cur_feats_no_drift = {f: rng.normal(0, 1, 300).tolist() for f in FEATURE_COLS[:4]}
    cur_feats_drifted = {
        FEATURE_COLS[0]: rng.normal(3, 1, 300).tolist(),  # V1 shifted
        **{f: rng.normal(0, 1, 300).tolist() for f in FEATURE_COLS[1:4]},
    }

    print("Smoke Test 2 - KS Test (no drift)")
    ks_no_drift = ks_test_features(ref_feats, cur_feats_no_drift)
    p_vals = list(ks_no_drift.values())
    drifted = [f for f, p in ks_no_drift.items() if p < KS_P_THRESHOLD]
    print(f"  Drifted features: {drifted} (expected: [])")
    print(f"  p-values: {ks_no_drift}")

    print("\nSmoke Test 3 - KS Test (V1 drifted)")
    ks_drifted = ks_test_features(ref_feats, cur_feats_drifted)
    drifted2 = [f for f, p in ks_drifted.items() if p < KS_P_THRESHOLD]
    print(f"  Drifted features: {drifted2} (expected: ['V1'])")
    assert FEATURE_COLS[0] in drifted2, f"Expected V1 in drifted features, got {drifted2}"
    print("  [OK] KS drift correctly detected on V1.\n")

    drift_flag, summary = detect_drift(
        reference_scores=ref_scores,
        current_scores=cur_scores,
        reference_features=ref_feats,
        current_features=cur_feats_drifted,
    )
    print("Smoke Test 4 - Combined detect_drift()")
    print(f"  drift_detected: {drift_flag}")
    print(f"  reason: {summary['reason']}")
    print(f"  PSI: {summary['score_psi']}")
    print(f"  KS drifted: {summary['ks_drifted_features']}")
    assert drift_flag, "Expected drift_detected=True"
    print("  [OK] Combined detection passed.\n")

    print("All smoke tests passed! [OK]")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        _smoke_test()
    else:
        print("Run with --smoke-test to validate drift detection logic.")
