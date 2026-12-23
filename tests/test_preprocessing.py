"""Rolling-feature leakage and forbidden-input checks."""

from __future__ import annotations

import numpy as np

from src.preprocessing import (
    FEATURE_COLUMNS,
    FORBIDDEN_INPUTS,
    build_rolling_features,
    validate_feature_inputs,
)


def test_identifiers_and_injection_flags_are_not_model_inputs(featured):
    assert not set(FORBIDDEN_INPUTS).intersection(FEATURE_COLUMNS)
    assert "event_id" not in FEATURE_COLUMNS
    assert "account_id" not in FEATURE_COLUMNS
    assert "injected_anomaly" not in FEATURE_COLUMNS
    validate_feature_inputs(featured)


def test_rolling_features_use_only_prior_events(known_events):
    features = build_rolling_features(known_events)
    first = features.iloc[0]
    second = features.iloc[1]
    third = features.iloc[2]
    assert first["prior_event_count"] == 0
    assert first["account_amount_ratio"] == 1
    assert first["robust_amount_z"] == 0
    assert second["account_amount_ratio"] == 2
    assert second["prior_event_count"] == 1
    assert second["burst_count_1h"] == 1
    assert third["account_amount_ratio"] == 1_000 / 150
    assert third["burst_count_1h"] == 2


def test_changing_future_event_does_not_change_earlier_features(known_events):
    before = build_rolling_features(known_events).iloc[1].copy()
    changed = known_events.copy()
    changed.loc[2, "amount_usd"] = 1_000_000
    after = build_rolling_features(changed).iloc[1]
    for column in FEATURE_COLUMNS:
        if isinstance(before[column], float | np.floating):
            assert np.isclose(before[column], after[column])
        else:
            assert before[column] == after[column]
