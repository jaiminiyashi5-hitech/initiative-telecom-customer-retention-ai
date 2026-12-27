"""Matplotlib chart functions for the Part C chart contract."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = pd.to_numeric(closed["resolution_hours"])
    means = closed.groupby("city")["resolution_hours"].mean().reindex(METRO_CITIES)
    fig, ax = plt.subplots()
    ax.bar(means.index, means.values)
    ax.set_ylabel("Mean resolution hours")
    ax.set_title(
        "Mean resolution hours by metro city (%d cities)" % len(METRO_CITIES)
    )
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    values = pd.to_numeric(tickets["resolution_hours"], errors="coerce").dropna()
    fig, ax = plt.subplots()
    ax.hist(values, bins=30)
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Ticket count")
    ax.set_title("Resolution hours distribution (%d closed tickets)" % len(values))
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    numeric = features.select_dtypes(include="number")
    correlation = numeric.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlation.columns)))
    ax.set_xticklabels(correlation.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(correlation.columns)))
    ax.set_yticklabels(correlation.columns)
    ax.set_title("Feature correlation matrix (%d columns)" % len(correlation.columns))
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    return fig
