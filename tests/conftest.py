"""Shared small payment fixtures for anomaly correctness checks."""

from __future__ import annotations

import pandas as pd
import pytest

from data.generate_data import generate_payments
from src.model import fit_anomaly_models
from src.preprocessing import build_rolling_features


@pytest.fixture(scope="session")
def events():
    return generate_payments(seed=42, n_events=1_000, n_accounts=40)


@pytest.fixture(scope="session")
def featured(events):
    return build_rolling_features(events)


@pytest.fixture(scope="session")
def scored(featured):
    return fit_anomaly_models(featured, seed=42)[1]


@pytest.fixture
def known_events():
    return pd.DataFrame(
        {
            "event_id": ["E1", "E2", "E3"],
            "account_id": ["A", "A", "A"],
            "timestamp": pd.to_datetime(["2025-01-01 10:00", "2025-01-01 10:30", "2025-01-01 11:00"]),
            "amount_usd": [100.0, 200.0, 1_000.0],
            "channel": ["online"] * 3,
            "merchant_category": ["Retail"] * 3,
            "recurring_payment": [False] * 3,
            "injected_anomaly": [False, False, True],
            "anomaly_type": ["normal", "normal", "unusual_amount"],
            "event_date": ["2025-01-01"] * 3,
            "split": ["train"] * 3,
        }
    )
