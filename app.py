"""Streamlit dashboard for the fictional Anomaly Detection Shield."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from data.generate_data import generate_payments
from src.evaluation import (
    daily_review_table,
    model_comparison,
    overall_review_metrics,
    weekend_breakdown,
)
from src.model import fit_anomaly_models, investigation_reason, rank_daily
from src.preprocessing import FEATURE_COLUMNS, build_rolling_features, validate_feature_inputs
from src.visualization import (
    amount_distribution_figure,
    anomaly_scatter_figure,
    timeline_figure,
    weekend_figure,
)
from src.workflow import (
    DEFAULT_SETTINGS,
    MODEL_COLUMNS,
    filter_results,
    reset_settings,
    results_to_csv,
    settings_changes,
    settings_to_json,
)

WORKFLOW_STEPS = ["1 · Inputs", "2 · Preparation", "3 · Analysis", "4 · Evaluation", "5 · Compare"]
st.set_page_config(
    page_title="Anomaly Detection Shield", page_icon="◆", layout="wide", initial_sidebar_state="expanded"
)
st.markdown("""<style>
[data-testid="stMainBlockContainer"]{padding-top:3.75rem!important}
.simulation-label {
    display:inline-flex;
    align-items:center;
    width:fit-content;
    max-width:100%;
    color:#42DCE8;
    background:rgba(66,220,232,.08);
    border:1px solid rgba(66,220,232,.35);
    border-radius:999px;
    padding:7px 16px;
    font-size:11px;
    line-height:1.4;
    font-weight:700;
    letter-spacing:1.25px;
    text-transform:uppercase;
    white-space:normal;
    overflow-wrap:anywhere;
    margin:0 0 20px;
}
h1 {
    color:#F8FAFC!important;
    font-size:clamp(24px,4vw,44px)!important;
    font-weight:800!important;
    line-height:1.18!important;
    margin:0 0 8px!important;
    max-width:980px;
}
</style>""",unsafe_allow_html=True)
st.markdown(
    """
<style>
:root {
    --navy: #080C16; --panel: rgba(16, 24, 39, 0.84); --cyan: #42DCE8;
    --orange: #FFAD66; --heading: #F4F8FB; --muted: #A9BACA;
    --border: rgba(66, 220, 232, 0.22);
}
.stApp { background: var(--navy); color: var(--heading); }
[data-testid="stMainBlockContainer"] { max-width: 1500px; padding-top: 2rem; padding-bottom: 4rem; }
[data-testid="stSidebar"] { background: #0C1320; border-right: 1px solid var(--border); }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 1rem; }
html, body, [class*="css"] {
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 16px; line-height: 1.6;
}
h1, h2, h3 { color: var(--heading); letter-spacing: -0.025em; line-height: 1.15; }
h1 { font-size: clamp(2.25rem, 4vw, 4.4rem); max-width: 980px; margin-bottom: 0.7rem; }
h2 { font-size: clamp(1.55rem, 2.3vw, 2.15rem); margin-top: 1.4rem; }
h3 { font-size: 1.15rem; }
p, li { color: #C5D1DD; }
.simulation-label {
    display: inline-block; color: var(--cyan); border: 1px solid var(--border); border-radius: 999px;
    padding: 0.25rem 0.72rem; font-size: 0.77rem; font-weight: 700;
    letter-spacing: 0.09em; text-transform: uppercase; margin-bottom: 1.25rem;
}
.lede { font-size: 1.16rem; max-width: 790px; color: #C5D1DD; }
.action-note { color: var(--cyan); font-weight: 650; margin: 0.5rem 0 1.4rem; }
.run-stamp {
    color: var(--muted); font-size: 0.84rem; font-variant-numeric: tabular-nums;
    border-top: 1px solid var(--border); padding-top: 0.9rem; margin-top: 1.5rem;
}
[data-testid="stMetric"] {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 1rem 1.1rem; min-height: 142px;
}
[data-testid="stMetricLabel"] { color: #B7C6D4; font-size: 0.88rem; }
[data-testid="stMetricValue"] { color: var(--heading); font-size: 2rem; font-variant-numeric: tabular-nums; }
[data-testid="stMetricDelta"] { font-size: 0.78rem; }
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"], [data-testid="stExpander"] {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
}
[data-testid="stPlotlyChart"] { padding: 0.3rem; overflow: hidden; }
[data-testid="stExpander"] { padding: 0 0.7rem; }
[data-testid="stRadio"] > div { gap: 0.45rem; }
[data-testid="stRadio"] label {
    background: rgba(16, 24, 39, 0.72); border: 1px solid transparent;
    padding: 0.55rem 0.8rem; border-radius: 8px;
}
[data-testid="stRadio"] label:has(input:checked) {
    border-color: var(--cyan); background: rgba(66, 220, 232, 0.09);
}
.stButton button, .stDownloadButton button {
    min-height: 44px; border-radius: 8px; border: 1px solid var(--border);
    background: #132333; color: var(--heading); font-weight: 650;
    transition: background-color 160ms ease-out, border-color 160ms ease-out;
}
.stButton button:hover, .stDownloadButton button:hover {
    background: #193142; border-color: var(--cyan); color: var(--heading);
}
.stButton button[kind="primary"] { background: var(--cyan); color: #071217; }
.stButton button[kind="primary"] p,
.stButton button[kind="primary"] span { color: #071217; }
.stButton button[kind="primary"]:hover,
.stButton button[kind="primary"]:hover p,
.stButton button[kind="primary"]:hover span { background: #7BE8F0; color: #071217; }
button:focus-visible, a:focus-visible, input:focus-visible, [tabindex]:focus-visible {
    outline: 3px solid var(--cyan) !important; outline-offset: 3px !important;
}
[role="dialog"] { max-height: 86vh; overflow-y: auto; }
.decision-callout {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 1rem 1.2rem; margin: 0.5rem 0 1rem;
}
.decision-callout strong { color: var(--heading); }
hr { border-color: var(--border) !important; }
@media (max-width: 700px) {
    [data-testid="stMainBlockContainer"] { padding: 4.5rem 0.85rem 3rem; }
    [data-testid="stHorizontalBlock"] { flex-direction: column; }
    [data-testid="stColumn"] { width: 100% !important; flex: 1 1 100% !important; min-width: 0 !important; }
    [data-testid="stRadio"] > div { flex-direction: column; }
    h1 { font-size: 2.35rem; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important; transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Generating payments and fitting unsupervised anomaly models…")
def load_run(seed: int, n_events: int):
    events = generate_payments(seed=seed, n_events=n_events)
    featured = build_rolling_features(events)
    validate_feature_inputs(featured)
    artifacts, scored = fit_anomaly_models(featured, seed=seed)
    return events, featured, artifacts, scored


def percentage(value: float) -> str:
    return "N/A" if not np.isfinite(value) else f"{value:.2%}"


def open_compare() -> None:
    st.session_state.workflow = "5 · Compare"


def open_analysis() -> None:
    st.session_state.workflow = "3 · Analysis"


def open_case() -> None:
    st.session_state.show_case = True


def close_case() -> None:
    st.session_state.show_case = False


def generate_sample() -> None:
    st.session_state.active_seed = int(st.session_state.seed_input)
    st.session_state.active_events = int(st.session_state.events_input)
    st.session_state.selected_date = None
    st.session_state.selected_event = None


def restore_default_scenario() -> None:
    defaults = reset_settings()
    st.session_state.active_seed = defaults["seed"]
    st.session_state.active_events = defaults["n_events"]
    st.session_state.seed_input = defaults["seed"]
    st.session_state.events_input = defaults["n_events"]
    st.session_state.model_choice = defaults["model"]
    st.session_state.daily_limit_input = defaults["daily_limit"]
    st.session_state.workflow = "5 · Compare"
    st.session_state.result_filter = defaults["result_filter"]
    st.session_state.selected_date = None
    st.session_state.selected_event = None


def reset_all() -> None:
    restore_default_scenario()
    st.session_state.workflow = DEFAULT_SETTINGS["workflow"]
    st.session_state.show_case = False


def select_date() -> None:
    st.session_state.selected_date = st.session_state.date_select
    st.session_state.selected_event = None


def select_event() -> None:
    st.session_state.selected_event = st.session_state.event_select


for key, value in (
    ("active_seed", DEFAULT_SETTINGS["seed"]),
    ("active_events", DEFAULT_SETTINGS["n_events"]),
    ("workflow", DEFAULT_SETTINGS["workflow"]),
    ("show_case", False),
    ("selected_date", None),
    ("selected_event", None),
):
    st.session_state.setdefault(key, value)

with st.sidebar:
    st.markdown("### Experiment controls")
    st.caption("Payments change only when you explicitly generate a sample.")
    st.number_input("Random seed", min_value=1, max_value=999_999, value=42, key="seed_input")
    st.selectbox(
        "Dataset scale",
        options=[8_000, 15_000, 25_000],
        index=1,
        format_func=lambda value: f"{value:,} payments · 400 accounts",
        key="events_input",
    )
    st.button("Generate fixed sample", on_click=generate_sample, width="stretch")
    st.divider()
    st.selectbox("Anomaly model", options=list(MODEL_COLUMNS), key="model_choice")
    st.slider(
        "Daily review limit",
        min_value=1,
        max_value=50,
        value=10,
        step=1,
        format="%d events/day",
        key="daily_limit_input",
        help="Review the highest-scoring events independently within each day.",
    )
    st.button(
        "One-click default scenario",
        on_click=restore_default_scenario,
        width="stretch",
        help="Restore seed 42, 15,000 payments, Isolation Forest, and 10 reviews/day.",
    )
    st.button("Reset everything", on_click=reset_all, width="stretch")
    st.divider()
    st.caption(
        "Fictional payments only. Alerts prioritize investigation; they do not confirm fraud, "
        "prevent losses, or represent deployed monitoring."
    )

raw_events, featured, artifacts, scored = load_run(
    int(st.session_state.active_seed), int(st.session_state.active_events)
)
model_name = st.session_state.model_choice
score_column = MODEL_COLUMNS[model_name]
daily_limit = int(st.session_state.daily_limit_input)
ranked = rank_daily(scored, score_column, daily_limit)
daily = daily_review_table(ranked)
current = overall_review_metrics(ranked)
at_30 = overall_review_metrics(rank_daily(scored, score_column, 30))
if st.session_state.selected_date not in set(ranked["event_date"]):
    st.session_state.selected_date = str(
        daily.sort_values(["total_anomalies", "event_date"], ascending=[False, True]).iloc[0]["event_date"]
    )
selected_date = st.session_state.selected_date
day_events = ranked.loc[ranked["event_date"] == selected_date].copy()
if st.session_state.selected_event not in set(day_events["event_id"]):
    st.session_state.selected_event = str(day_events.iloc[0]["event_id"])
selected_event = day_events.loc[day_events["event_id"] == st.session_state.selected_event].iloc[0]


@st.dialog("Anomaly Detection Shield · Case study", width="large", on_dismiss=close_case)
def show_case_study() -> None:
    at_10 = overall_review_metrics(rank_daily(scored, score_column, 10))
    st.markdown("## Executive summary")
    st.write(
        f"This educational simulation asks how many high-scoring payments a fictional review "
        f"team should inspect each day. At {daily_limit} reviews per day, the {model_name} "
        f"detects {current['detected_anomalies']:,} of {current['total_anomalies']:,} injected "
        f"anomalies, with precision {percentage(current['precision'])}, recall "
        f"{percentage(current['recall'])}, and {current['false_positives']:,} false positives."
    )
    st.markdown("## Problem")
    st.write(
        "Review capacity is limited. A higher daily limit can detect more anomalies on fixed "
        "rankings, but it also creates more false positives. Injected labels make evaluation "
        "possible; they are never model inputs and do not represent real fraud confirmations."
    )
    st.markdown("## Data")
    st.write(
        f"The fixed run uses seed {st.session_state.active_seed}, {len(raw_events):,} fictional "
        f"payments across 400 accounts and 45 days. It includes recurring payments, weekend "
        f"spikes, unusual injected amounts, and short bursts. Chronological partitions are 60% "
        f"train, 20% validation, and 20% test."
    )
    st.markdown("## Method")
    st.write(
        "Rolling features use only prior events from the same account: median amount ratio, "
        "robust amount z-score, minutes since the previous event, one-hour burst count, and "
        "prior event count. Timestamp fields add weekend, hour, and channel. Isolation Forest "
        "fits on training events only. The robust statistical rule uses the same rolling features "
        "without injected labels."
    )
    st.markdown("## Measured results")
    comparison = pd.DataFrame(
        [
            {"Daily limit": "10 events/day", **at_10},
            {"Daily limit": "30 events/day", **at_30},
        ]
    )
    display = comparison[
        [
            "Daily limit",
            "review_count",
            "detected_anomalies",
            "false_positives",
            "missed_anomalies",
            "precision",
            "recall",
        ]
    ].copy()
    for column in ("precision", "recall"):
        display[column] = display[column].map(percentage)
    display.columns = [
        "Daily limit",
        "Reviews",
        "Detected",
        "False positives",
        "Missed",
        "Precision",
        "Recall",
    ]
    st.dataframe(display, hide_index=True, width="stretch")
    st.markdown("## Limitations")
    st.write(
        "The simulator defines normal and injected behavior, but real fraud changes tactics and "
        "may not look unusual. Weekend spikes can create false positives. Scores prioritize review "
        "and do not estimate fraud probability, prevented loss, customer harm, or deployment impact."
    )
    st.markdown("## Guided experiment")
    st.write(
        f"Moving from 10 to 30 daily reviews changes detected anomalies from "
        f"{at_10['detected_anomalies']:,} to {at_30['detected_anomalies']:,}, while false "
        f"positives change from {at_10['false_positives']:,} to {at_30['false_positives']:,}. "
        f"Compare days, selected events, and weekend behavior to understand the trade-off."
    )
    if st.button("Close case study", type="primary"):
        close_case()
        st.rerun()


if st.session_state.show_case:
    show_case_study()

st.markdown(
    '<div class="simulation-label">SYNTHETIC DEMONSTRATION · EDUCATIONAL SIMULATION</div>',
    unsafe_allow_html=True,
)
st.title("Anomaly Detection Shield")
header_left, header_right = st.columns([3.2, 1.1], vertical_alignment="center")
with header_left:
    st.markdown(
        '<p class="lede">Explore a review decision: how many high-scoring payments should a '
        "fictional investigation team inspect each day, and what slips below the cutoff?</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="action-note">First action → compare 10 and 30 reviews per day.</p>', unsafe_allow_html=True
    )
with header_right:
    st.button("View Case Study", on_click=open_case, width="stretch")
    st.button("Open guided experiment", on_click=open_compare, type="primary", width="stretch")

st.radio("Workflow", WORKFLOW_STEPS, horizontal=True, key="workflow", label_visibility="collapsed")
st.markdown(
    f'<div class="run-stamp">Fixed events · seed {st.session_state.active_seed} · '
    f"{len(raw_events):,} payments · {model_name} · {daily_limit} reviews/day · {selected_date}</div>",
    unsafe_allow_html=True,
)
workflow = st.session_state.workflow

if workflow == "1 · Inputs":
    st.subheader("Review at a glance")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Detected anomalies · count",
        f"{current['detected_anomalies']:,}",
        delta=f"{current['detected_anomalies'] - at_30['detected_anomalies']:+,} vs 30/day",
        delta_color="off",
    )
    kpi2.metric(
        "Precision · alert share",
        percentage(current["precision"]),
        delta=f"{(current['precision'] - at_30['precision']) * 100:+.2f} pp vs 30/day",
        delta_color="off",
    )
    kpi3.metric(
        "Recall · anomalies found",
        percentage(current["recall"]),
        delta=f"{(current['recall'] - at_30['recall']) * 100:+.2f} pp vs 30/day",
        delta_color="off",
    )
    kpi4.metric(
        "False positives · count",
        f"{current['false_positives']:,}",
        delta=f"{current['false_positives'] - at_30['false_positives']:+,} vs 30/day",
        delta_color="inverse",
    )

    st.subheader("Daily detection timeline")
    st.plotly_chart(timeline_figure(daily))
    st.markdown(
        f"**What this means:** at {daily_limit} reviews per day, {current['detected_anomalies']:,} "
        f"injected anomalies are detected and {current['missed_anomalies']:,} remain below daily "
        f"cutoffs. Larger budgets cannot reduce detections on these fixed rankings, but they can "
        f"increase false positives. An alert is an investigation priority, not a fraud verdict."
    )
    with st.expander("Table alternative · daily review results"):
        table = daily.copy()
        for column in ("precision", "recall"):
            table[column] = table[column].map(percentage)
        st.dataframe(table, hide_index=True, width="stretch")
    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("The fixed experiment")
        st.write(
            "Only **Generate fixed sample** regenerates payments. Capacity, date, and event "
            "selection reuse the same fitted models and scores. Event IDs and injection flags "
            "are excluded from model inputs."
        )
    with right:
        st.subheader("Selected event")
        st.write(
            f"**{selected_event['event_id']}** · {selected_event['account_id']} · "
            f"USD {selected_event['amount_usd']:,.2f} · daily rank {int(selected_event['day_rank'])}."
        )
        st.button("Inspect timeline and evidence", on_click=open_analysis)

elif workflow == "2 · Preparation":
    st.subheader("Inputs → leakage-safe preparation")
    st.write(
        "Each preview row is a fictional payment. Rolling statistics at row t use only earlier "
        "rows from the same account. The first account event receives neutral ratio/z-score "
        "fallbacks and a large prior-gap fallback rather than using current history."
    )
    preview_columns = [
        "event_id",
        "account_id",
        "timestamp",
        "amount_usd",
        "channel",
        "merchant_category",
        "recurring_payment",
        "split",
    ]
    st.dataframe(raw_events[preview_columns].head(15), hide_index=True, width="stretch")
    quality_left, quality_right = st.columns([1, 1.4])
    with quality_left:
        st.markdown("### Dataset and feature checks")
        checks = pd.DataFrame(
            [
                {"Check": "Payments", "Value": len(raw_events)},
                {"Check": "Accounts", "Value": raw_events["account_id"].nunique()},
                {"Check": "Recurring payments", "Value": int(raw_events["recurring_payment"].sum())},
                {"Check": "Weekend events", "Value": int(featured["is_weekend"].sum())},
                {"Check": "Injected anomalies", "Value": int(raw_events["injected_anomaly"].sum())},
                {"Check": "Training events", "Value": int((raw_events["split"] == "train").sum())},
                {"Check": "Model input columns", "Value": len(FEATURE_COLUMNS)},
                {
                    "Check": "Missing feature values",
                    "Value": int(featured[FEATURE_COLUMNS].isna().sum().sum()),
                },
            ]
        )
        st.dataframe(checks, hide_index=True, width="stretch")
        st.caption(
            "Injection labels appear only in evaluation and investigation truth sections. "
            "Event IDs, account IDs, split labels, and injection flags are not model features."
        )
    with quality_right:
        st.plotly_chart(amount_distribution_figure(featured))
    st.markdown("### Actual rolling features")
    feature_preview = featured[["event_id", "timestamp", *FEATURE_COLUMNS]].head(12)
    st.dataframe(feature_preview, hide_index=True, width="stretch")
    st.info(
        "Modeling assumption: unusual recent behavior relative to an account's own history is "
        "worth review. This can surface outliers, but normal seasonal or recurring changes may "
        "look anomalous, and coordinated fraud may resemble ordinary activity."
    )

elif workflow == "3 · Analysis":
    st.subheader("Analysis → timeline, scatterplot, and investigation")
    st.write(
        "Choose a date and event. The scatterplot diamond, investigation row, and evidence panel "
        "update together. Circles and crosses distinguish alerts from below-limit events without "
        "relying on color."
    )
    date_options = sorted(ranked["event_date"].unique())
    st.selectbox(
        "Investigation date",
        options=date_options,
        index=date_options.index(selected_date),
        key="date_select",
        on_change=select_date,
    )
    selected_date = st.session_state.selected_date
    day_events = ranked.loc[ranked["event_date"] == selected_date].copy()
    if st.session_state.selected_event not in set(day_events["event_id"]):
        st.session_state.selected_event = str(day_events.iloc[0]["event_id"])
    selected_event = day_events.loc[day_events["event_id"] == st.session_state.selected_event].iloc[0]
    st.plotly_chart(timeline_figure(daily))
    st.plotly_chart(anomaly_scatter_figure(day_events, st.session_state.selected_event))

    list_left, detail_right = st.columns([1.45, 0.75])
    with list_left:
        st.markdown("### Ranked investigation table")
        table = (
            day_events[
                [
                    "day_rank",
                    "event_id",
                    "account_id",
                    "timestamp",
                    "amount_usd",
                    "anomaly_score",
                    "alert",
                    "injected_anomaly",
                ]
            ]
            .head(30)
            .copy()
        )
        table.columns = [
            "Rank",
            "Event",
            "Account",
            "Timestamp",
            "Amount (USD)",
            "Score",
            "Alert",
            "Injected (evaluation only)",
        ]
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Top 30 rows shown; exports contain all dates and ranks.")
    with detail_right:
        st.markdown("### Event evidence")
        st.selectbox(
            "Inspected event",
            options=day_events["event_id"].tolist(),
            index=day_events["event_id"].tolist().index(st.session_state.selected_event),
            key="event_select",
            on_change=select_event,
        )
        selected_event = day_events.loc[day_events["event_id"] == st.session_state.selected_event].iloc[0]
        alert_label = "ALERT" if selected_event["alert"] else "BELOW LIMIT"
        st.markdown(
            f"<div class='decision-callout'><strong>{selected_event['event_id']} · {alert_label}</strong><br>"
            f"Account · {selected_event['account_id']}<br>"
            f"Amount · <strong>USD {selected_event['amount_usd']:,.2f}</strong><br>"
            f"Daily rank · <strong>{int(selected_event['day_rank'])}</strong><br>"
            f"Score · <strong>{selected_event['anomaly_score']:.4f}</strong></div>",
            unsafe_allow_html=True,
        )
        st.write(f"**Observable reason:** {investigation_reason(selected_event)}")
        st.write(
            f"**Evaluation truth, not a model input:** {selected_event['anomaly_type']} "
            f"(injected = {bool(selected_event['injected_anomaly'])})."
        )
        evidence = pd.DataFrame(
            {
                "Feature": [
                    "Prior-median amount ratio",
                    "Robust amount z-score",
                    "Prior events in last hour",
                    "Minutes since previous",
                    "Weekend",
                    "Recurring payment",
                ],
                "Value": [
                    f"{selected_event['account_amount_ratio']:.3f}",
                    f"{selected_event['robust_amount_z']:+.3f}",
                    int(selected_event["burst_count_1h"]),
                    f"{selected_event['minutes_since_previous_log']:.3f} (log1p)",
                    int(selected_event["is_weekend"]),
                    bool(selected_event["recurring_payment"]),
                ],
            }
        )
        st.dataframe(evidence, hide_index=True, width="stretch")

elif workflow == "4 · Evaluation":
    st.subheader("Evaluation → models and weekend false positives")
    st.write(
        f"Both models use identical events and the same {daily_limit}-event daily review limit. "
        "PR AUC summarizes ranking across all events; precision and recall apply only to the "
        "current daily capacity."
    )
    comparison = model_comparison(scored, MODEL_COLUMNS, daily_limit)
    display = comparison.copy()
    for column in ("precision", "recall", "pr_auc"):
        display[column] = display[column].map(
            lambda value, column=column: "N/A"
            if not np.isfinite(value)
            else (f"{value:.2%}" if column != "pr_auc" else f"{value:.4f}")
        )
    display.columns = [
        "Model",
        "Daily limit",
        "Reviews",
        "Detected",
        "False positives",
        "Missed",
        "Total anomalies",
        "Precision",
        "Recall",
        "PR AUC",
    ]
    st.dataframe(display, hide_index=True, width="stretch")

    st.subheader("A case where the method performs poorly")
    breakdown = weekend_breakdown(ranked)
    st.plotly_chart(weekend_figure(breakdown))
    weekend = breakdown.loc[breakdown["segment"] == "Weekend"].iloc[0]
    weekday = breakdown.loc[breakdown["segment"] == "Weekday"].iloc[0]
    st.write(
        f"Normal weekend spending spikes can look anomalous. Weekend alerts produce "
        f"**{int(weekend['false_positives']):,} false positives** with precision "
        f"**{percentage(weekend['precision'])}**, compared with **{int(weekday['false_positives']):,}** "
        f"and **{percentage(weekday['precision'])}** on weekdays. Weekend precision is higher "
        f"in this run, but the remaining false positives show that calendar patterns alone "
        f"cannot separate normal variation from fraud. A high score is not proof of fraud."
    )
    with st.expander("Table alternative · weekend and weekday review results"):
        table = breakdown.copy()
        for column in ("precision", "recall"):
            table[column] = table[column].map(percentage)
        st.dataframe(table, hide_index=True, width="stretch")
    with st.expander("Daily precision and recall, including no-positive days"):
        table = daily.copy()
        for column in ("precision", "recall"):
            table[column] = table[column].map(percentage)
        st.dataframe(table, hide_index=True, width="stretch")

elif workflow == "5 · Compare":
    st.subheader("Guided experiment → 10 versus 30 reviews per day")
    st.write(
        "Both scenarios reuse the same payments, rolling features, model scores, and injected "
        "evaluation labels. Only daily review capacity changes. Larger limits cannot reduce "
        "detections on these fixed rankings."
    )
    st.button(
        "Run the one-click default scenario",
        on_click=restore_default_scenario,
        type="primary",
        help="Seed 42 · 15,000 payments · Isolation Forest · 10 reviews/day",
    )
    scenario_limits = sorted({10, 30, daily_limit})
    scenarios = pd.DataFrame(
        [
            {
                "limit": limit,
                **overall_review_metrics(rank_daily(scored, score_column, limit)),
            }
            for limit in scenario_limits
        ]
    )
    display = scenarios.copy()
    display["limit"] = display["limit"].map(
        lambda value: f"{value} events/day" + (" · current" if value == daily_limit else "")
    )
    for column in ("precision", "recall"):
        display[column] = display[column].map(percentage)
    display.columns = [
        "Daily limit",
        "Reviews",
        "Detected",
        "False positives",
        "Missed",
        "Total anomalies",
        "Precision",
        "Recall",
    ]
    st.dataframe(display, hide_index=True, width="stretch")

    at_10 = overall_review_metrics(rank_daily(scored, score_column, 10))
    st.markdown(
        f"**Plain-language reading:** moving from 10 to 30 reviews per day adds "
        f"**{at_30['review_count'] - at_10['review_count']:,} reviews**, detects "
        f"**{at_30['detected_anomalies'] - at_10['detected_anomalies']:+,} additional anomalies**, "
        f"and changes false positives from **{at_10['false_positives']:,}** to "
        f"**{at_30['false_positives']:,}**. Recall changes from **{percentage(at_10['recall'])}** "
        f"to **{percentage(at_30['recall'])}**. This is review prioritization, not fraud confirmation."
    )
    current_settings = {
        "seed": int(st.session_state.active_seed),
        "n_events": int(st.session_state.active_events),
        "model": model_name,
        "daily_limit": daily_limit,
    }
    changes = settings_changes(current_settings)
    if changes:
        st.info(
            "Settings changed from the default scenario:\n" + "\n".join(f"- {change}" for change in changes)
        )
    else:
        st.success(
            "No settings changed: this is the default 10-review scenario with seed 42 and 15,000 payments."
        )

    st.markdown("### Selected date across review limits")
    day_scenarios = []
    for limit in scenario_limits:
        day_ranked = rank_daily(scored.loc[scored["event_date"] == selected_date], score_column, limit)
        day_scenarios.append({"Daily limit": f"{limit} events/day", **overall_review_metrics(day_ranked)})
    day_display = pd.DataFrame(day_scenarios)
    for column in ("precision", "recall"):
        day_display[column] = day_display[column].map(percentage)
    st.dataframe(day_display, hide_index=True, width="stretch")

    st.subheader("Export the current ranking")
    st.selectbox(
        "Filter ranked events",
        ["All ranked events", "Alerts at current limit", "Missed anomalies", "False positives"],
        key="result_filter",
    )
    filtered = filter_results(ranked, st.session_state.result_filter)
    if filtered.empty:
        st.info(
            "No events match this filter. Choose another filter for a populated CSV; "
            "an empty export keeps its header."
        )
    st.write(
        f"**{len(filtered):,} events** ready to export. "
        "Ranks and alerts reflect the current model and capacity."
    )
    export_settings = {
        **current_settings,
        "selected_date": selected_date,
        "selected_event": st.session_state.selected_event,
        "result_filter": st.session_state.result_filter,
        "score_column": score_column,
        "feature_columns": FEATURE_COLUMNS,
    }
    csv_col, json_col = st.columns(2)
    csv_col.download_button(
        "Download filtered events · CSV",
        data=results_to_csv(filtered),
        file_name="anomaly_review_results.csv",
        mime="text/csv",
        width="stretch",
    )
    json_col.download_button(
        "Download reproducible settings · JSON",
        data=settings_to_json(export_settings),
        file_name="anomaly_review_settings.json",
        mime="application/json",
        width="stretch",
    )
    with st.expander("Preview exported rows"):
        st.dataframe(filtered.head(25), hide_index=True, width="stretch")

st.markdown("---")
st.caption(
    "Sital Nayee · Constellations of Intelligence · Anomaly Detection Shield. "
    "Fictional payments and educational simulation only; no fraud, loss-prevention, or deployment claims."
)
