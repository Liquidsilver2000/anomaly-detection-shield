"""Accessible payment timeline, anomaly scatter, and diagnostic charts."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

CYAN = "#42DCE8"
ORANGE = "#FFAD66"
MUTED = "#9DB0C3"
TEXT = "#F4F8FB"
GRID = "rgba(112, 157, 171, 0.16)"


def style_figure(figure: go.Figure, height: int = 400) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 56, "r": 24, "t": 48, "b": 54},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, Helvetica Neue, Arial, sans-serif", "color": TEXT, "size": 13},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hoverlabel={"bgcolor": "#101827", "font": {"color": TEXT}},
        colorway=[CYAN, ORANGE, "#B7A6FF"],
    )
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return figure


def timeline_figure(daily: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for column, name, color, dash, symbol in (
        ("total_anomalies", "Injected anomalies · dotted", MUTED, "dot", "circle"),
        ("detected_anomalies", "Detected at capacity · solid", CYAN, "solid", "diamond"),
        ("false_positives", "False positives · dashed", ORANGE, "dash", "x"),
    ):
        figure.add_trace(
            go.Scatter(
                x=daily["event_date"],
                y=daily[column],
                mode="lines+markers",
                name=name,
                line={"color": color, "dash": dash, "width": 2.5},
                marker={"symbol": symbol, "size": 7},
                hovertemplate="Date %{x}<br>Count %{y:,}<extra></extra>",
            )
        )
    figure.update_xaxes(title="Payment date")
    figure.update_yaxes(title="Events per day", rangemode="tozero")
    return style_figure(figure)


def anomaly_scatter_figure(day_events: pd.DataFrame, selected_event: str) -> go.Figure:
    figure = go.Figure()
    for alerted, label, symbol, color in (
        (False, "Below review limit · cross", "x", MUTED),
        (True, "Alert · circle", "circle", CYAN),
    ):
        group = day_events.loc[day_events["alert"] == alerted]
        figure.add_trace(
            go.Scatter(
                x=group["timestamp"],
                y=group["amount_usd"],
                mode="markers",
                name=label,
                marker={
                    "size": 9,
                    "symbol": symbol,
                    "opacity": 0.75,
                    "color": group["anomaly_score"] if alerted else color,
                    "colorscale": [[0, CYAN], [1, ORANGE]],
                    "showscale": False,
                },
                customdata=group[["event_id", "account_id", "anomaly_score", "day_rank"]],
                hovertemplate=(
                    "%{customdata[0]} · %{customdata[1]}<br>Amount $%{y:,.2f}"
                    "<br>Score %{customdata[2]:.3f}<br>Daily rank %{customdata[3]}<extra></extra>"
                ),
            )
        )
    selected = day_events.loc[day_events["event_id"] == selected_event]
    figure.add_trace(
        go.Scatter(
            x=selected["timestamp"],
            y=selected["amount_usd"],
            mode="markers",
            name="Inspected · diamond",
            marker={
                "size": 20,
                "symbol": "diamond",
                "color": "rgba(0,0,0,0)",
                "line": {"color": ORANGE, "width": 3},
            },
            hoverinfo="skip",
        )
    )
    figure.update_xaxes(title="Payment timestamp")
    figure.update_yaxes(title="Amount (USD, log scale)", type="log")
    return style_figure(figure, height=430)


def amount_distribution_figure(events: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for split, color in (("train", CYAN), ("validation", "#B7A6FF"), ("test", ORANGE)):
        group = events.loc[events["split"] == split]
        figure.add_trace(
            go.Histogram(
                x=group["log_amount"], name=split.title(), nbinsx=45, opacity=0.58, marker={"color": color}
            )
        )
    figure.update_layout(barmode="overlay")
    figure.update_xaxes(title="Natural log of payment amount")
    figure.update_yaxes(title="Events")
    return style_figure(figure, height=350)


def weekend_figure(breakdown: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for column, name, color in (
        ("precision", "Precision", CYAN),
        ("false_positives", "False positives", ORANGE),
    ):
        figure.add_trace(
            go.Bar(
                x=breakdown["segment"],
                y=breakdown[column],
                name=name,
                marker={"color": color},
                text=breakdown[column],
                textposition="outside",
            )
        )
    figure.update_layout(barmode="group")
    figure.update_xaxes(title="Payment segment")
    figure.update_yaxes(title="Precision or false-positive count")
    return style_figure(figure, height=360)
