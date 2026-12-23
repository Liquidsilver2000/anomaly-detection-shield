"""Leakage-safe rolling payment features computed only from prior events."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "log_amount",
    "account_amount_ratio",
    "robust_amount_z",
    "minutes_since_previous_log",
    "burst_count_1h",
    "is_weekend",
    "hour_of_day",
    "is_online",
    "prior_event_count",
]
FORBIDDEN_INPUTS = {"event_id", "account_id", "injected_anomaly", "anomaly_type", "split"}


def build_rolling_features(events: pd.DataFrame) -> pd.DataFrame:
    """Compute each row using only timestamp metadata and earlier account rows."""
    ordered = events.sort_values(["account_id", "timestamp", "event_id"]).copy()
    frames = []
    for _, group in ordered.groupby("account_id", sort=False):
        amounts = group["amount_usd"].to_numpy(dtype=float)
        log_amounts = np.log(amounts)
        timestamps = group["timestamp"].to_numpy(dtype="datetime64[ns]")
        count = len(group)
        prior_median = np.full(count, np.nan)
        prior_log_median = np.full(count, np.nan)
        prior_mad = np.full(count, np.nan)
        minutes = np.full(count, np.nan)
        bursts = np.zeros(count, dtype=int)
        for index in range(count):
            if index:
                prior_median[index] = np.median(amounts[:index])
                prior_log_median[index] = np.median(log_amounts[:index])
                prior_mad[index] = np.median(np.abs(log_amounts[:index] - prior_log_median[index]))
                minutes[index] = (timestamps[index] - timestamps[index - 1]) / np.timedelta64(1, "m")
                bursts[index] = int(
                    np.sum((timestamps[index] - timestamps[:index]) <= np.timedelta64(60, "m"))
                )
        ratio = np.divide(
            amounts,
            prior_median,
            out=np.ones(count, dtype=float),
            where=np.isfinite(prior_median) & (prior_median > 0),
        )
        robust_z = np.divide(
            log_amounts - prior_log_median,
            1.4826 * prior_mad + 0.05,
            out=np.zeros(count, dtype=float),
            where=np.isfinite(prior_log_median),
        )
        group["log_amount"] = log_amounts
        group["account_amount_ratio"] = ratio
        group["robust_amount_z"] = robust_z
        group["minutes_since_previous_log"] = np.log1p(np.nan_to_num(minutes, nan=1_000_000))
        group["burst_count_1h"] = bursts
        group["prior_event_count"] = np.arange(count)
        frames.append(group)
    featured = pd.concat(frames).sort_values("timestamp", ignore_index=True)
    featured["is_weekend"] = (featured["timestamp"].dt.dayofweek >= 5).astype(int)
    featured["hour_of_day"] = featured["timestamp"].dt.hour.astype(int)
    featured["is_online"] = (featured["channel"] == "online").astype(int)
    assert not set(FORBIDDEN_INPUTS).intersection(FEATURE_COLUMNS)
    return featured


def validate_feature_inputs(events: pd.DataFrame) -> None:
    """Ensure identifiers and injection truth cannot enter model inputs."""
    forbidden = set(FORBIDDEN_INPUTS).intersection(FEATURE_COLUMNS)
    if forbidden:
        raise AssertionError(f"Forbidden model inputs: {sorted(forbidden)}")
    if events[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("model features contain missing values")
