# Data dictionary

All accounts, payments, and injected patterns are fictional. Dates make chronological validation possible but do not represent real transactions.

| Field | Type / units | Description | Model role |
|---|---|---|---|
| `event_id` | string, PAY-000001 onward | Unique payment identifier and deterministic tie-breaker | Excluded from inputs |
| `account_id` | string, ACCT-0001–ACCT-0400 | Fictional account identifier | Rolling group only; excluded from inputs |
| `timestamp` | datetime | Fictional payment time | Chronology and calendar features |
| `event_date` | YYYY-MM-DD | Date used for independent daily review | Ranking group |
| `amount_usd` | USD, positive | Fictional payment amount | Raw source for numeric features |
| `channel` | online / card_present | Payment channel | `is_online` source |
| `merchant_category` | Groceries / Travel / Utilities / Dining / Retail / Digital | Merchant grouping | Descriptive only |
| `recurring_payment` | Boolean | Every seventh account event with low amount noise | Recurring-pattern explanation |
| `injected_anomaly` | Boolean | Whether the event was artificially altered | Evaluation only; never an input |
| `anomaly_type` | normal / unusual_amount / burst | Injected pattern label | Evaluation only; never an input |
| `split` | train / validation / test | Chronological partition | Fitting/reporting only |
| `log_amount` | natural log USD | Log-transformed payment amount | Numeric predictor |
| `account_amount_ratio` | ratio | Amount ÷ prior account median amount; first event = 1 | Numeric predictor |
| `robust_amount_z` | float | Log amount deviation from prior median, scaled by prior MAD + 0.05 | Numeric predictor and robust score |
| `minutes_since_previous_log` | log1p minutes | Log of minutes since previous account event; first event uses 1,000,000 minutes before log1p | Numeric predictor |
| `burst_count_1h` | integer count | Earlier account events within the prior 60 minutes | Numeric predictor and robust score |
| `is_weekend` | 0/1 | Saturday or Sunday | Numeric predictor and diagnostic segment |
| `hour_of_day` | integer, 0–23 | Timestamp hour | Numeric predictor |
| `is_online` | 0/1 | Online channel indicator | Numeric predictor |
| `prior_event_count` | integer, ≥0 | Number of earlier account events | Numeric predictor |
| `isolation_score` | float | Negated Isolation Forest `score_samples`; higher is more anomalous | Fixed ranking score |
| `robust_score` | float | Absolute robust z-score + burst and amount-ratio terms | Fixed baseline score |
| `anomaly_score` | float | Currently selected model's score | Daily ranking |
| `day_rank` | integer, 1–N | Descending-score rank within payment date | Alert cutoff |
| `alert` | Boolean | `day_rank <= daily review limit` | Review decision |

## Generation assumptions

- Account base amounts and preferred hours vary. Recurring events have small multiplicative noise; other events have larger variation.
- Non-recurring weekend events receive a 1.25–1.75 amount multiplier, creating normal false-positive opportunities.
- Unusual injected amounts are 6–16× the original payment. Burst groups are three payments within four minutes at 2–3.5× original amounts.
- Injection truth is kept in separate evaluation fields and never used to train or score models.

## Missingness, noise, and edge cases

The default generator creates **no missing raw values**. Rolling features have explicit first-event fallbacks. A day with no injected positives returns N/A recall. Empty filtered exports retain their CSV headers. Larger budgets cannot reduce detections on fixed rankings. Invalid seeds, event counts, account counts, and daily limits raise explicit errors.
