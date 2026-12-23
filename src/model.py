"""Unsupervised Isolation Forest, robust scoring, and daily alert ranking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.preprocessing import FEATURE_COLUMNS


@dataclass
class AnomalyArtifacts:
    isolation_forest: IsolationForest
    feature_columns: list[str]


def fit_anomaly_models(events: pd.DataFrame, seed: int = 42) -> tuple[AnomalyArtifacts, pd.DataFrame]:
    """Fit on chronological training events only and score all events once."""
    train = events.loc[events["split"] == "train"]
    if train.empty:
        raise ValueError("training partition is empty")
    isolation = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination="auto",
        random_state=seed,
        n_jobs=1,
    )
    isolation.fit(train[FEATURE_COLUMNS])
    scored = events.copy()
    scored["isolation_score"] = -isolation.score_samples(events[FEATURE_COLUMNS])
    scored["robust_score"] = (
        np.abs(scored["robust_amount_z"])
        + 0.65 * scored["burst_count_1h"]
        + 0.15 * np.maximum(scored["account_amount_ratio"] - 1, 0)
    )
    return AnomalyArtifacts(isolation, FEATURE_COLUMNS.copy()), scored


def rank_daily(events: pd.DataFrame, score_column: str, daily_limit: int) -> pd.DataFrame:
    """Rank fixed scores independently within each date and apply review capacity."""
    if daily_limit < 1:
        raise ValueError("daily_limit must be at least 1")
    ranked = events.copy()
    ranked["anomaly_score"] = ranked[score_column]
    ranked = ranked.sort_values(["event_date", "anomaly_score", "event_id"], ascending=[True, False, True])
    ranked["day_rank"] = ranked.groupby("event_date").cumcount() + 1
    ranked["alert"] = ranked["day_rank"] <= daily_limit
    return ranked


def investigation_reason(event: pd.Series) -> str:
    """Explain an alert using observable rolling features, never injection truth."""
    reasons = []
    if event["account_amount_ratio"] >= 3:
        reasons.append(f"Amount is {event['account_amount_ratio']:.1f}× the prior account median")
    if abs(event["robust_amount_z"]) >= 3:
        reasons.append(f"Robust amount z-score is {event['robust_amount_z']:+.2f}")
    if event["burst_count_1h"] >= 2:
        reasons.append(f"{int(event['burst_count_1h'])} earlier events occurred within one hour")
    if event["is_weekend"]:
        reasons.append("Weekend spending pattern may be a normal spike")
    if event["recurring_payment"]:
        reasons.append("Recurring payment pattern")
    return "; ".join(reasons) if reasons else "High combined anomaly score without a dominant single driver"
