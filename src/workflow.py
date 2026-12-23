"""Settings, alert filters, and reproducible export helpers."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

DEFAULT_SETTINGS: dict[str, Any] = {
    "seed": 42,
    "n_events": 15_000,
    "model": "Isolation Forest",
    "daily_limit": 10,
    "workflow": "1 · Inputs",
    "result_filter": "All ranked events",
    "selected_event": None,
    "selected_date": None,
}
MODEL_COLUMNS = {"Isolation Forest": "isolation_score", "Robust statistical rule": "robust_score"}


def reset_settings() -> dict[str, Any]:
    return DEFAULT_SETTINGS.copy()


def settings_changes(current: dict[str, Any], reference: dict[str, Any] | None = None) -> list[str]:
    base = reset_settings() if reference is None else reference
    labels = {
        "seed": "random seed",
        "n_events": "event count",
        "model": "model",
        "daily_limit": "daily review limit",
    }
    changes = []
    for key, label in labels.items():
        if current.get(key) != base.get(key):
            before = base.get(key)
            after = current.get(key)
            if key == "daily_limit":
                before = f"{before} events/day"
                after = f"{after} events/day"
            elif key == "n_events":
                before = f"{before:,} events"
                after = f"{after:,} events"
            changes.append(f"{label}: {before} → {after}")
    return changes


def filter_results(results: pd.DataFrame, filter_name: str) -> pd.DataFrame:
    if filter_name == "All ranked events":
        return results.copy()
    if filter_name == "Alerts at current limit":
        return results.loc[results["alert"]].copy()
    if filter_name == "Missed anomalies":
        return results.loc[(results["injected_anomaly"]) & (~results["alert"])].copy()
    if filter_name == "False positives":
        return results.loc[(~results["injected_anomaly"]) & (results["alert"])].copy()
    raise ValueError(f"Unknown result filter: {filter_name}")


def results_to_csv(results: pd.DataFrame) -> bytes:
    ordered = [
        "event_id",
        "account_id",
        "timestamp",
        "event_date",
        "amount_usd",
        "channel",
        "merchant_category",
        "recurring_payment",
        "anomaly_score",
        "day_rank",
        "alert",
        "injected_anomaly",
        "anomaly_type",
        "split",
    ]
    missing = set(ordered).difference(results.columns)
    if missing:
        raise ValueError(f"Cannot export; missing columns: {sorted(missing)}")
    return results[ordered].to_csv(index=False, float_format="%.8f").encode("utf-8")


def settings_to_json(settings: dict[str, Any]) -> bytes:
    payload = {
        "project": "Anomaly Detection Shield",
        "data_kind": "fictional time-ordered payment events",
        "settings": settings,
        "rolling_features": "prior account events only; current and future rows excluded",
        "labels": "injection flags used for evaluation only, never model inputs",
        "review_rule": "descending anomaly score per day; deterministic event ID tie-break",
    }
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
