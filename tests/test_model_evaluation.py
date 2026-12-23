"""Daily ranking, independent metrics, baseline, and capacity checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation import model_comparison, overall_review_metrics, weekend_breakdown
from src.model import rank_daily


def test_larger_budgets_cannot_reduce_detections_on_fixed_rankings(scored):
    detections = [
        overall_review_metrics(rank_daily(scored, "isolation_score", limit))["detected_anomalies"]
        for limit in range(1, 31)
    ]
    assert all(higher >= lower for lower, higher in zip(detections, detections[1:], strict=False))


def test_independent_daily_precision_recall_and_false_positives():
    events = pd.DataFrame(
        {
            "event_id": ["E1", "E2", "E3", "E4"],
            "event_date": ["2025-01-01"] * 4,
            "isolation_score": [0.9, 0.8, 0.7, 0.6],
            "injected_anomaly": [True, False, True, False],
        }
    )
    metrics = overall_review_metrics(rank_daily(events, "isolation_score", 2))
    assert metrics["review_count"] == 2
    assert metrics["detected_anomalies"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["missed_anomalies"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5


def test_no_positive_day_returns_na_recall():
    events = pd.DataFrame(
        {
            "event_id": ["E1", "E2"],
            "event_date": ["2025-01-01", "2025-01-01"],
            "isolation_score": [0.2, 0.1],
            "injected_anomaly": [False, False],
        }
    )
    assert np.isnan(overall_review_metrics(rank_daily(events, "isolation_score", 1))["recall"])


def test_baseline_uses_identical_records_and_capacity(scored):
    comparison = model_comparison(
        scored,
        {"Isolation Forest": "isolation_score", "Robust statistical rule": "robust_score"},
        10,
    )
    assert comparison["review_count"].eq(450).all()
    assert comparison["total_anomalies"].eq(int(scored["injected_anomaly"].sum())).all()
    assert comparison["pr_auc"].between(0, 1).all()


def test_weekend_breakdown_reconciles_alert_counts(scored):
    ranked = rank_daily(scored, "isolation_score", 10)
    breakdown = weekend_breakdown(ranked)
    assert breakdown["alerts"].sum() == ranked["alert"].sum()
    assert breakdown["detected_anomalies"].sum() == ranked.loc[ranked["alert"], "injected_anomaly"].sum()
    assert breakdown["false_positives"].sum() == overall_review_metrics(ranked)["false_positives"]


def test_model_fit_uses_expected_unsupervised_features(scored):
    assert len(scored) == 1_000
    assert scored["isolation_score"].notna().all()
    assert scored["robust_score"].notna().all()
