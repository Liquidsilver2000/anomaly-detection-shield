# Anomaly Detection Shield

**How many high-scoring payments should a fictional investigation team review each day—and which injected anomalies remain below the cutoff?**

This standalone Streamlit project compares **10 and 30 daily review limits** using Isolation Forest and a robust statistical rule. It links an event timeline to an anomaly scatterplot and ranked investigation table while keeping injected labels out of model inputs.

![Populated Anomaly Detection Shield dashboard](assets/screenshots/dashboard.png)

## Guided experiment

1. Open the app directly to the populated dashboard.
2. Select **Open guided experiment**.
3. Compare detected anomalies, false positives, misses, precision, and recall.
4. Change daily capacity or select a date and event. Rolling features and model scores stay fixed unless **Generate fixed sample** is explicitly chosen.
5. Export filtered ranked events as CSV and reproducible settings as JSON.

![Guided 10 versus 30 daily reviews experiment](assets/screenshots/experiment.png)

### Reproducible default findings

Seed **42**, **15,000** payments across **400** accounts, Isolation Forest:

| Daily limit | Reviews | Detected | False positives | Missed | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| 10/day | 450 | 181 of 216 | 269 | 35 | 40.22% | 83.80% |
| 30/day | 1,350 | 201 of 216 | 1,149 | 15 | 14.89% | 93.06% |

At 10 reviews/day, the robust statistical rule detects **170 anomalies** with **280 false positives** and **78.70% recall**. These are synthetic review metrics, not fraud confirmations or loss-prevention estimates.

## Workflow

```mermaid
flowchart LR
    A[Inputs<br/>seed · payments · daily limit] --> B[Preparation<br/>prior-only rolling features]
    B --> C[Analysis<br/>timeline ↔ scatter ↔ investigation]
    C --> D[Evaluation<br/>precision · recall · weekend false positives]
    D --> E[Compare<br/>10 vs 30/day · CSV/JSON]
    E -. capacity only; fixed scores .-> A
```

Every workflow step exposes events, transformations, calculations, or measured results. A keyboard-accessible case-study dialog explains the executive summary, problem, data, method, current results, limitations, and guided experiment.

## Setup

Requires **Python 3.11**, CPU only. Runtime uses no network, keys, external fonts, or remote assets. Direct dependencies are pinned in `requirements.txt`; development tools are in `requirements-dev.txt`.

### Windows PowerShell

```powershell
cd anomaly-detection-shield
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

### Linux / macOS Bash

```bash
cd anomaly-detection-shield
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

## Verification

From the project root with the environment activated:

```bash
python -m pip check
python -m pytest -q
python -m ruff check .
jupyter execute --inplace notebooks/exploratory_analysis.ipynb
```

PowerShell uses the same commands after activation. The notebook begins with documented working-directory setup and imports the same local functions as the app. Tests cover reproducibility, schema, forbidden inputs, prior-only rolling features, independent daily metrics, no-positive days, capacity monotonicity, baseline comparisons, reset, exports, and Streamlit interactions.

## Project guide

```text
anomaly-detection-shield/
├── app.py                         # Streamlit workflow and native accessible dialog
├── .streamlit/config.toml         # Offline launch and navy/cyan theme
├── data/generate_data.py          # Fictional payments and injected patterns
├── src/preprocessing.py           # Prior-only rolling features and input checks
├── src/model.py                   # Isolation Forest, robust score, daily ranking
├── src/evaluation.py              # Daily metrics, baseline, weekend breakdown
├── src/visualization.py           # Timeline, scatterplot, diagnostic charts
├── src/workflow.py                # Defaults, filters, CSV/JSON exports
├── notebooks/exploratory_analysis.ipynb
├── tests/                        # Unit and app interaction checks
├── docs/methodology.md            # Features, metrics, findings, limitations
├── docs/data_dictionary.md        # Fields, units, and edge cases
└── assets/screenshots/            # Genuine app captures
```

To materialize the default payment history outside the app:

```bash
python -m data.generate_data --seed 42 --events 15000 --accounts 400 --output data/payment_events.csv
```

Generated CSVs and model artifacts are ignored; source generators remain tracked.

## Methodology and limitations

See [methodology](docs/methodology.md) for rolling formulas, model details, measured findings, and the weekend false-positive example. See the [data dictionary](docs/data_dictionary.md) for field-level definitions and generation assumptions.

Real anomaly detection requires evolving fraud tactics, concept-drift monitoring, investigator feedback, customer-impact review, and governance. This educational project does not estimate real fraud probability or deployment impact.
