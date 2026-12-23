"""Streamlit smoke and guided-interaction tests for the anomaly app."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_app() -> AppTest:
    return AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()


def click(app: AppTest, label: str) -> AppTest:
    return next(item for item in app.button if item.label == label).click().run()


def test_app_opens_populated_without_exceptions():
    app = make_app()
    assert not app.exception
    assert app.title[0].value == "Anomaly Detection Shield"
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Detected anomalies · count"] == "181"
    assert metrics["Precision · alert share"] == "40.22%"
    assert metrics["Recall · anomalies found"] == "83.80%"
    assert metrics["False positives · count"] == "269"


def test_guided_capacity_change_reuses_fixed_scores():
    app = make_app()
    next(item for item in app.slider if item.key == "daily_limit_input").set_value(30).run()
    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Detected anomalies · count"] == "201"
    assert metrics["Precision · alert share"] == "14.89%"
    assert metrics["Recall · anomalies found"] == "93.06%"
    assert metrics["False positives · count"] == "1,149"


def test_reset_restores_default_data_selection_and_metrics():
    app = make_app()
    next(item for item in app.slider if item.key == "daily_limit_input").set_value(25).run()
    app = click(app, "Open guided experiment")
    app = click(app, "Reset everything")
    assert not app.exception
    assert app.session_state["active_seed"] == 42
    assert app.session_state["active_events"] == 15_000
    assert app.session_state["workflow"] == "1 · Inputs"
    assert app.session_state["selected_date"] == "2025-05-10"
    assert next(item for item in app.slider if item.key == "daily_limit_input").value == 10
    assert next(item for item in app.metric if item.label == "Detected anomalies · count").value == "181"


def test_case_study_dialog_opens_with_dynamic_results():
    app = make_app()
    app = click(app, "View Case Study")
    assert not app.exception
    markdown = "\n".join(item.value for item in app.markdown)
    assert "Executive summary" in markdown
    assert "181" in markdown
    assert "Measured results" in markdown
    assert "Guided experiment" in markdown
    app = click(app, "Close case study")
    assert not app.exception
    assert not app.session_state["show_case"]


def test_analysis_date_and_event_selection_is_linked():
    app = make_app()
    app = click(app, "Inspect timeline and evidence")
    assert not app.exception
    assert app.session_state["workflow"] == "3 · Analysis"
    selector = next(item for item in app.selectbox if item.key == "event_select")
    options = list(selector.options)
    if len(options) > 1:
        selector.set_value(options[1]).run()
    assert not app.exception
    assert app.session_state["selected_event"] in options


def test_comparison_and_export_view_is_populated():
    app = make_app()
    app = click(app, "Open guided experiment")
    assert not app.exception
    assert app.session_state["workflow"] == "5 · Compare"
    text = "\n".join(item.value for item in app.markdown)
    assert "adds **900 reviews**" in text
    assert "detects **+20 additional anomalies**" in text
    filters = [item for item in app.selectbox if item.key == "result_filter"]
    assert len(filters) == 1
    filters[0].set_value("Alerts at current limit").run()
    assert not app.exception
    assert any("450 events" in item.value for item in app.markdown)
