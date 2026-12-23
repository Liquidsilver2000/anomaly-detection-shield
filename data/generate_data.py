"""Generate time-ordered fictional payments with rare injected anomalies."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MERCHANT_CATEGORIES = ["Groceries", "Travel", "Utilities", "Dining", "Retail", "Digital"]


def generate_payments(seed: int = 42, n_events: int = 15_000, n_accounts: int = 400) -> pd.DataFrame:
    """Create recurring payments, weekend spikes, unusual amounts, and bursts."""
    if not 1 <= seed <= 999_999:
        raise ValueError("seed must be between 1 and 999,999")
    if n_events < 1_000 or n_events > 200_000:
        raise ValueError("n_events must be between 1,000 and 200,000")
    if n_accounts < 10 or n_accounts > 10_000:
        raise ValueError("n_accounts must be between 10 and 10,000")
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-04-01")
    counts = np.full(n_accounts, n_events // n_accounts, dtype=int)
    counts[: n_events % n_accounts] += 1
    records = []

    for account_index, count in enumerate(counts, start=1):
        account_id = f"ACCT-{account_index:04d}"
        base_amount = float(np.clip(rng.lognormal(np.log(120), 0.65), 20, 5_000))
        preferred_hour = int(rng.integers(7, 23))
        days = np.sort(rng.integers(0, 45, size=count))
        for event_index, day in enumerate(days):
            timestamp = start + pd.to_timedelta(int(day), unit="D")
            timestamp += pd.to_timedelta(int(np.clip(rng.normal(preferred_hour, 2), 0, 23)), unit="h")
            timestamp += pd.to_timedelta(int(rng.integers(0, 60)), unit="m")
            recurring = event_index % 7 == 0
            amount = base_amount * float(rng.normal(1.0, 0.015 if recurring else 0.22))
            if timestamp.dayofweek >= 5 and not recurring:
                amount *= float(rng.uniform(1.25, 1.75))
            records.append(
                {
                    "account_id": account_id,
                    "timestamp": timestamp,
                    "amount_usd": round(max(1.0, amount), 2),
                    "channel": "online" if rng.random() < 0.65 else "card_present",
                    "merchant_category": str(rng.choice(MERCHANT_CATEGORIES)),
                    "recurring_payment": recurring,
                }
            )

    events = pd.DataFrame(records).sort_values("timestamp", ignore_index=True)
    events["injected_anomaly"] = False
    events["anomaly_type"] = "normal"

    unusual_count = max(1, round(n_events * 0.008))
    unusual_indices = rng.choice(len(events), size=unusual_count, replace=False)
    events.loc[unusual_indices, "amount_usd"] = (
        events.loc[unusual_indices, "amount_usd"] * rng.uniform(6, 16, unusual_count)
    ).round(2)
    events.loc[unusual_indices, "injected_anomaly"] = True
    events.loc[unusual_indices, "anomaly_type"] = "unusual_amount"

    burst_groups = max(1, round(n_accounts * 0.08))
    burst_accounts = rng.choice(events["account_id"].unique(), size=burst_groups, replace=False)
    for account_id in burst_accounts:
        indices = events.index[events["account_id"] == account_id].to_numpy()
        if len(indices) < 4:
            continue
        start_position = int(rng.integers(1, len(indices) - 2))
        group = indices[start_position : start_position + 3]
        normal = events.loc[group, "injected_anomaly"].to_numpy().any()
        if normal:
            continue
        first_time = events.loc[group[0], "timestamp"]
        events.loc[group[1], "timestamp"] = first_time + pd.to_timedelta(2, unit="m")
        events.loc[group[2], "timestamp"] = first_time + pd.to_timedelta(4, unit="m")
        events.loc[group, "amount_usd"] = (events.loc[group, "amount_usd"] * rng.uniform(2.0, 3.5)).round(2)
        events.loc[group, "injected_anomaly"] = True
        events.loc[group, "anomaly_type"] = "burst"

    events = events.sort_values("timestamp", ignore_index=True)
    events.insert(0, "event_id", [f"PAY-{index:06d}" for index in range(1, len(events) + 1)])
    events["event_date"] = events["timestamp"].dt.date.astype(str)
    events["split"] = pd.cut(
        np.arange(len(events)),
        bins=[-1, int(len(events) * 0.60) - 1, int(len(events) * 0.80) - 1, len(events)],
        labels=["train", "validation", "test"],
    ).astype(str)
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--events", type=int, default=15_000)
    parser.add_argument("--accounts", type=int, default=400)
    parser.add_argument("--output", type=Path, default=Path("data/payment_events.csv"))
    args = parser.parse_args()
    events = generate_payments(args.seed, args.events, args.accounts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(args.output, index=False)
    print(f"Wrote {len(events):,} payments to {args.output}")


if __name__ == "__main__":
    main()
