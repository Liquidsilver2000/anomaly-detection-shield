"""Payment reproducibility, schema, and chronological split checks."""

from __future__ import annotations

import pandas as pd

from data.generate_data import generate_payments


def test_generation_is_reproducible():
    first = generate_payments(seed=42, n_events=1_000, n_accounts=40)
    second = generate_payments(seed=42, n_events=1_000, n_accounts=40)
    pd.testing.assert_frame_equal(first, second)


def test_schema_accounts_timestamps_and_injected_rarity(events):
    assert len(events) == 1_000
    assert events["account_id"].nunique() == 40
    assert events["event_id"].is_unique
    assert events["timestamp"].is_monotonic_increasing
    assert not events.isna().any().any()
    assert 0 < events["injected_anomaly"].sum() < 50
    assert set(events["anomaly_type"]).issuperset({"normal", "unusual_amount", "burst"})


def test_recurring_and_weekend_patterns_exist(events, featured):
    assert events["recurring_payment"].sum() > 0
    assert featured["is_weekend"].sum() > 0
    assert events["channel"].isin(["online", "card_present"]).all()


def test_chronological_partitions_are_ordered_and_complete(events):
    counts = events.groupby("split").size()
    assert counts.to_dict() == {"train": 600, "validation": 200, "test": 200}
    assert events["split"].iloc[0] == "train"
    assert events["split"].iloc[-1] == "test"
    assert (events["timestamp"].diff().dropna() >= pd.Timedelta(0)).all()


def test_different_seed_changes_payments_not_schema():
    first = generate_payments(seed=42, n_events=1_000, n_accounts=40)
    second = generate_payments(seed=43, n_events=1_000, n_accounts=40)
    assert first.columns.equals(second.columns)
    assert not first.equals(second)
