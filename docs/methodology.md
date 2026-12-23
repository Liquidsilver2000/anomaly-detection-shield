# Methodology

## Question and scope

The project asks: **how many high-scoring payments should a fictional investigation team review each day, and which injected anomalies remain below the cutoff?** It is an educational anomaly-ranking simulation. Alerts are investigation priorities, not fraud confirmations, probabilities, prevented losses, or deployment claims.

## Synthetic payments

`data/generate_data.py` creates 15,000 time-ordered payments across 400 accounts and 45 days. Accounts have lognormal base amounts and preferred hours. Every seventh account event is recurring with low amount noise. Other payments vary more, with multiplicative weekend spikes. Channels and merchant categories add realistic categorical context.

Two injected patterns provide evaluation truth:

- **Unusual amounts:** randomly selected payments are multiplied by 6–16.
- **Bursts:** groups of three payments are placed within four minutes and multiplied by 2–3.5.

The default run contains 216 injected anomalies. Injection flags and anomaly types are excluded from every model input and used only for evaluation.

## Chronological partitions and rolling features

The ordered events are split 60% train, 20% validation, and 20% test by position. Isolation Forest fits on training events only. All later scores remain fixed while review capacity changes.

For each account, features at row \(t\) use only rows before \(t\):

- prior-median amount ratio;
- robust log-amount z-score using median absolute deviation;
- log of minutes since the previous payment;
- number of earlier payments within one hour;
- prior event count.

Timestamp-derived features are log amount, weekend, hour, and online channel. First account events use ratio 1 and z-score 0, with a large log-gap fallback rather than current or future history. Event IDs, account IDs, split labels, and injection truth are never predictors.

## Models and daily review

**Isolation Forest** uses 200 trees with random_state 42 and CPU-only fitting. Its negated `score_samples` output becomes a higher-is-more-anomalous score.

The **robust statistical rule** combines absolute robust amount z-score, one-hour burst count, and excess amount ratio. It is unsupervised and uses the same events and rolling features without injected labels.

Within each date, events are sorted by descending anomaly score with event ID as a deterministic tie-breaker. The top 10 or 30 become review alerts. Larger limits cannot reduce detections on fixed rankings.

## Metrics

- **Detected anomalies:** injected anomalies among alerts.
- **False positives:** non-injected events among alerts.
- **Missed anomalies:** injected anomalies outside alerts.
- **Precision:** detected anomalies ÷ all alerts.
- **Recall:** detected anomalies ÷ all injected anomalies.
- **PR AUC:** average precision over all ranked events, independent of daily capacity.
- **Weekend breakdown:** alert precision and false positives split by calendar segment.

If a day has no injected positives, its recall is N/A. Precision remains defined by its alerts.

## Default measured findings

Seed 42, 15,000 payments, Isolation Forest:

| Daily limit | Reviews | Detected | False positives | Missed | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| 10/day | 450 | 181 of 216 | 269 | 35 | 40.22% | 83.80% |
| 30/day | 1,350 | 201 of 216 | 1,149 | 15 | 14.89% | 93.06% |

At 10 reviews/day, the robust statistical rule detects 170 anomalies with 280 false positives and 78.70% recall. At 30, it detects 192 with 1,158 false positives and 88.89% recall. Increasing capacity finds more injected events but produces many more false positives.

## Failure illustration and limitations

Normal weekend spending spikes can create false positives. At 10 reviews/day, weekend alerts contain 57 false positives with 52.50% precision, while weekday alerts contain 212 with 35.76% precision. Weekend precision is higher in this run, but the remaining false positives show that calendar patterns alone cannot separate normal variation from fraud.

Real anomaly detection requires evolving fraud tactics, concept-drift monitoring, investigator feedback, customer-impact review, and governance. The simulator does not model those processes or real fraud probability.
