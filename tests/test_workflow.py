"""Reset, settings changes, alert filters, and export checks."""

from __future__ import annotations

import io
import json

import pandas as pd

from src.workflow import (
    DEFAULT_SETTINGS,
    filter_results,
    reset_settings,
    results_to_csv,
    settings_changes,
    settings_to_json,
)


def test_reset_restores_fresh_defaults():
    first = reset_settings()
    first["daily_limit"] = 50
    second = reset_settings()
    assert second == DEFAULT_SETTINGS
    assert second["seed"] == 42
    assert second["n_events"] == 15_000
    assert second["daily_limit"] == 10


def test_comparison_states_changed_settings():
    current = {**reset_settings(), "daily_limit": 30, "model": "Robust statistical rule"}
    changes = settings_changes(current)
    assert any("10 events/day → 30 events/day" in change for change in changes)
    assert any("Isolation Forest → Robust statistical rule" in change for change in changes)
    assert settings_changes(reset_settings()) == []


def test_filters_identify_alerts_misses_and_false_positives(scored):
    from src.model import rank_daily

    ranked = rank_daily(scored, "isolation_score", 10)
    alerts = filter_results(ranked, "Alerts at current limit")
    missed = filter_results(ranked, "Missed anomalies")
    false_positives = filter_results(ranked, "False positives")
    assert alerts["alert"].all()
    assert missed["injected_anomaly"].all()
    assert not missed["alert"].any()
    assert not false_positives["injected_anomaly"].any()
    assert false_positives["alert"].all()


def test_csv_export_round_trip_has_exact_filtered_rows(scored):
    from src.model import rank_daily

    ranked = rank_daily(scored, "isolation_score", 10)
    alerts = filter_results(ranked, "Alerts at current limit")
    restored = pd.read_csv(io.BytesIO(results_to_csv(alerts)))
    assert len(restored) == len(alerts)
    assert restored["event_id"].tolist() == alerts["event_id"].tolist()
    assert restored["alert"].all()


def test_empty_export_keeps_header(scored):
    from src.model import rank_daily

    empty = rank_daily(scored, "isolation_score", 10).iloc[0:0]
    restored = pd.read_csv(io.BytesIO(results_to_csv(empty)))
    assert restored.empty
    assert "event_id" in restored.columns


def test_json_export_contains_leakage_and_ranking_controls():
    payload = json.loads(settings_to_json(reset_settings()))
    assert payload["settings"]["seed"] == 42
    assert payload["settings"]["n_events"] == 15_000
    assert "prior account events only" in payload["rolling_features"]
    assert "never model inputs" in payload["labels"]
