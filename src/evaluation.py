"""Daily precision, recall, missed-anomaly, and baseline evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.model import rank_daily


def daily_review_table(ranked: pd.DataFrame) -> pd.DataFrame:
    """Evaluate alerts independently per day, including no-positive days."""
    rows = []
    for date, group in ranked.groupby("event_date", sort=True):
        alerts = group.loc[group["alert"]]
        anomalies = int(group["injected_anomaly"].sum())
        detected = int(alerts["injected_anomaly"].sum())
        false_positives = int(len(alerts) - detected)
        rows.append(
            {
                "event_date": date,
                "events": len(group),
                "review_count": len(alerts),
                "total_anomalies": anomalies,
                "detected_anomalies": detected,
                "false_positives": false_positives,
                "missed_anomalies": anomalies - detected,
                "precision": detected / len(alerts) if len(alerts) else 0.0,
                "recall": detected / anomalies if anomalies else np.nan,
            }
        )
    return pd.DataFrame(rows)


def overall_review_metrics(ranked: pd.DataFrame) -> dict[str, float | int]:
    daily = daily_review_table(ranked)
    detected = int(daily["detected_anomalies"].sum())
    false_positives = int(daily["false_positives"].sum())
    anomalies = int(daily["total_anomalies"].sum())
    reviews = int(daily["review_count"].sum())
    return {
        "review_count": reviews,
        "detected_anomalies": detected,
        "false_positives": false_positives,
        "missed_anomalies": anomalies - detected,
        "total_anomalies": anomalies,
        "precision": detected / reviews if reviews else 0.0,
        "recall": detected / anomalies if anomalies else np.nan,
    }


def model_comparison(events: pd.DataFrame, score_columns: dict[str, str], daily_limit: int) -> pd.DataFrame:
    """Compare models on identical events, labels, and daily capacity."""
    rows = []
    for model_name, score_column in score_columns.items():
        ranked = rank_daily(events, score_column, daily_limit)
        rows.append(
            {
                "model": model_name,
                "daily_limit": daily_limit,
                **overall_review_metrics(ranked),
                "pr_auc": average_precision_score(events["injected_anomaly"], events[score_column]),
            }
        )
    return pd.DataFrame(rows)


def weekend_breakdown(ranked: pd.DataFrame) -> pd.DataFrame:
    """Expose false-positive behavior on normal weekend spending spikes."""
    rows = []
    for label, mask in (
        ("Weekend", ranked["is_weekend"] == 1),
        ("Weekday", ranked["is_weekend"] == 0),
    ):
        group = ranked.loc[mask]
        alerts = group.loc[group["alert"]]
        detected = int(alerts["injected_anomaly"].sum())
        anomalies = int(group["injected_anomaly"].sum())
        rows.append(
            {
                "segment": label,
                "events": len(group),
                "alerts": len(alerts),
                "detected_anomalies": detected,
                "false_positives": int(len(alerts) - detected),
                "precision": detected / len(alerts) if len(alerts) else 0.0,
                "recall": detected / anomalies if anomalies else np.nan,
            }
        )
    return pd.DataFrame(rows)
