"""Plotly Chart Builders for SupeRR Selector War Room Dashboard.

Generates responsive, interactive sports analytics visualizations with consistent dark styling.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Common dark layout configuration
THEME_BG = "#131d31"
THEME_PAPER = "#0d1527"
THEME_GRID = "#1e293b"
THEME_TEXT = "#e2e8f0"


def _apply_dark_layout(fig: go.Figure, title: str, x_title: str, y_title: str) -> go.Figure:
    """Apply uniform high-end dark styling to any Plotly figure."""
    fig.update_layout(
        title={
            "text": f"<b>{title}</b>",
            "x": 0.02,
            "xanchor": "left",
            "font": {"size": 15, "color": "#f8fafc"},
        },
        plot_bgcolor=THEME_BG,
        paper_bgcolor=THEME_PAPER,
        font={"family": "-apple-system, sans-serif", "color": THEME_TEXT, "size": 11},
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
        xaxis={
            "title": f"<b>{x_title}</b>",
            "gridcolor": THEME_GRID,
            "zerolinecolor": "#475569",
            "showline": True,
            "linecolor": THEME_GRID,
        },
        yaxis={
            "title": f"<b>{y_title}</b>",
            "gridcolor": THEME_GRID,
            "zerolinecolor": "#475569",
            "showline": True,
            "linecolor": THEME_GRID,
        },
        legend={
            "bgcolor": "rgba(13, 21, 39, 0.8)",
            "bordercolor": THEME_GRID,
            "borderwidth": 1,
            "font": {"size": 10},
        },
    )
    return fig


def build_performance_uncertainty_chart(
    df: pd.DataFrame,
    role: str,
    highlight_pid: Optional[int] = None,
) -> go.Figure:
    """Plot Posterior Mean vs Deliveries (log scale) with 95% Credible Interval error bars."""
    deliv_col = "deliveries_faced" if role.lower() == "batter" or role.lower() == "batting" else "deliveries_bowled"
    color_accent = "#38bdf8" if "bat" in role.lower() else "#34d399"
    ecolor_accent = "rgba(56, 189, 248, 0.3)" if "bat" in role.lower() else "rgba(52, 211, 153, 0.3)"

    qual = df[df["primary_eligible"] == True].copy()
    sub = df[df["primary_eligible"] == False].copy()

    fig = go.Figure()

    # Subthreshold players (small, muted)
    if len(sub) > 0:
        fig.add_trace(
            go.Scatter(
                x=sub["bayesian_posterior_mean"],
                y=sub[deliv_col],
                mode="markers",
                marker=dict(size=4, color="#64748b", opacity=0.35),
                name=f"Subthreshold ({len(sub)})",
                hovertext=sub["player_name"],
                hovertemplate="<b>%{hovertext}</b><br>Post Mean: %{x:.4f}<br>Balls: %{y:,}<extra></extra>",
            )
        )

    # Qualified players with error bars
    if len(qual) > 0:
        fig.add_trace(
            go.Scatter(
                x=qual["bayesian_posterior_mean"],
                y=qual[deliv_col],
                mode="markers",
                marker=dict(size=7, color=color_accent, opacity=0.85, line=dict(width=1, color="#ffffff")),
                error_x=dict(
                    type="data",
                    array=1.95996 * qual["posterior_standard_error"],
                    color=ecolor_accent,
                    thickness=1,
                    width=2,
                ),
                name=f"Qualified ({len(qual)})",
                hovertext=qual["player_name"],
                customdata=np.stack((qual["ci_95_lower"], qual["ci_95_upper"], qual["primary_rank"]), axis=-1),
                hovertemplate=(
                    "<b>%{hovertext}</b> (Rank #%{customdata[2]:.0f})<br>"
                    "Post Mean: %{x:.4f} RAA/ball<br>"
                    "95% CI: [%{customdata[0]:.4f}, %{customdata[1]:.4f}]<br>"
                    "Balls: %{y:,}<extra></extra>"
                ),
            )
        )

    # Highlight specific player if requested
    if highlight_pid is not None and highlight_pid in df["player_id"].values:
        p_row = df[df["player_id"] == highlight_pid].iloc[0]
        fig.add_trace(
            go.Scatter(
                x=[p_row["bayesian_posterior_mean"]],
                y=[p_row[deliv_col]],
                mode="markers+text",
                marker=dict(size=14, color="#f59e0b", symbol="star", line=dict(width=2, color="#ffffff")),
                text=[f"<b>{p_row['player_name']}</b>"],
                textposition="top center",
                name="Selected Player",
                hoverinfo="skip",
            )
        )

    # Baseline line (0.0 RAA/ball)
    fig.add_vline(x=0.0, line_width=1.5, line_dash="dash", line_color="#ef4444")
    fig.update_yaxes(type="log")

    return _apply_dark_layout(
        fig,
        f"{role.capitalize()} Reliability: Posterior Performance vs 95% Credible Interval",
        "Empirical Bayes Posterior Mean (Runs Above Average per Ball)",
        f"Career Deliveries (Log Scale)",
    )


def build_population_distribution_chart(
    df: pd.DataFrame,
    role: str,
    highlight_val: Optional[float] = None,
    player_name: Optional[str] = None,
) -> go.Figure:
    """Histogram / KDE of posterior mean across qualified population."""
    qual = df[df["primary_eligible"] == True].copy()
    color_accent = "#38bdf8" if "bat" in role.lower() else "#34d399"

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=qual["bayesian_posterior_mean"],
            nbinsx=30,
            marker_color=color_accent,
            opacity=0.75,
            name="Qualified Players",
            hovertemplate="Posterior Range: %{x}<br>Count: %{y}<extra></extra>",
        )
    )

    fig.add_vline(x=0.0, line_width=1.5, line_dash="dash", line_color="#ef4444")

    if highlight_val is not None:
        fig.add_vline(
            x=highlight_val,
            line_width=2.5,
            line_color="#f59e0b",
            annotation_text=f"{player_name or 'Player'}: {highlight_val:+.4f}",
            annotation_position="top right",
        )

    return _apply_dark_layout(
        fig,
        f"{role.capitalize()} Talent Distribution (Empirical Bayes Shrunk Rates)",
        "Posterior Mean (RAA/ball)",
        "Number of Players",
    )


def build_metric_a_vs_metric_b_chart(df: pd.DataFrame, role: str) -> go.Figure:
    """Scatter of Metric A (per delivery) vs Metric B (per pressure unit)."""
    qual = df[df["primary_eligible"] == True].copy()
    color_accent = "#38bdf8" if "bat" in role.lower() else "#34d399"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=qual["metric_a_per_delivery"],
            y=qual["metric_b_per_pressure_unit"],
            mode="markers",
            marker=dict(
                size=qual["high_pressure_deliveries"],
                sizemode="area",
                sizeref=2.0 * max(qual["high_pressure_deliveries"]) / (18.0**2),
                sizemin=4,
                color=color_accent,
                opacity=0.7,
                line=dict(width=1, color="#1e293b"),
            ),
            hovertext=qual["player_name"],
            customdata=np.stack((qual["high_pressure_deliveries"], qual["mean_pressure_exposure"]), axis=-1),
            hovertemplate=(
                "<b>%{hovertext}</b><br>"
                "Metric A (per ball): %{x:.4f}<br>"
                "Metric B (per pressure unit): %{y:.4f}<br>"
                "HP Balls: %{customdata[0]:,}<br>"
                "Mean Pressure Faced: %{customdata[1]:.3f}<extra></extra>"
            ),
        )
    )

    fig.add_vline(x=0.0, line_width=1, line_dash="dot", line_color="#ef4444")
    fig.add_hline(y=0.0, line_width=1, line_dash="dot", line_color="#ef4444")

    return _apply_dark_layout(
        fig,
        f"{role.capitalize()} Contextual Comparison: Metric A (Per Ball) vs Metric B (Per Pressure Unit)",
        "Metric A: Pressure-Weighted Contribution Per Ball",
        "Metric B: Execution Rate Efficiency Per Pressure Unit",
    )


def build_rank_comparison_chart(df: pd.DataFrame, role: str) -> go.Figure:
    """Primary Posterior Rank vs Conservative Lower Bound Rank along y=x equality."""
    qual = df[df["primary_eligible"] == True].copy()
    color_accent = "#38bdf8" if "bat" in role.lower() else "#34d399"
    n_qual = len(qual)

    fig = go.Figure()
    # Equality line
    fig.add_trace(
        go.Scatter(
            x=[1, n_qual],
            y=[1, n_qual],
            mode="lines",
            line=dict(color="#64748b", dash="dash", width=1.5),
            name="Identical Rank (y=x)",
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=qual["primary_rank"],
            y=qual["lower_bound_rank"],
            mode="markers",
            marker=dict(size=7, color=color_accent, opacity=0.8, line=dict(width=1, color="#1e293b")),
            hovertext=qual["player_name"],
            customdata=np.stack((qual["bayesian_posterior_mean"], qual["ci_95_lower"], qual["reliability_index_R"]), axis=-1),
            hovertemplate=(
                "<b>%{hovertext}</b><br>"
                "Primary Rank (Post Mean): #%{x}<br>"
                "Conservative Rank (Lower CI): #%{y}<br>"
                "Post Mean: %{customdata[0]:.4f}<br>"
                "Lower CI: %{customdata[1]:.4f}<br>"
                "Reliability R: %{customdata[2]:.2f}<extra></extra>"
            ),
            name="Qualified Players",
        )
    )

    return _apply_dark_layout(
        fig,
        f"{role.capitalize()} Ranking Sensitivity: Primary Mean vs Conservative Lower Bound",
        "Primary Rank (by Posterior Mean)",
        "Conservative Rank (by Lower 95% Credible Bound)",
    )


def build_sample_size_vs_uncertainty_chart(bat_df: pd.DataFrame, bowl_df: pd.DataFrame) -> go.Figure:
    """Plot sample size vs posterior standard error confirming 1/sqrt(n) shrinkage."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=bat_df["deliveries_faced"],
            y=bat_df["posterior_standard_error"],
            mode="markers",
            marker=dict(size=5, color="#38bdf8", opacity=0.55),
            name="Batters (N=824)",
            hovertext=bat_df["player_name"],
            hovertemplate="<b>%{hovertext}</b><br>Balls Faced: %{x:,}<br>Posterior SE: %{y:.4f}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=bowl_df["deliveries_bowled"],
            y=bowl_df["posterior_standard_error"],
            mode="markers",
            marker=dict(size=5, color="#34d399", opacity=0.55),
            name="Bowlers (N=596)",
            hovertext=bowl_df["player_name"],
            hovertemplate="<b>%{hovertext}</b><br>Balls Bowled: %{x:,}<br>Posterior SE: %{y:.4f}<extra></extra>",
        )
    )

    fig.update_xaxes(type="log")

    return _apply_dark_layout(
        fig,
        "Empirical Bayes Shrinkage: Sample Size vs Posterior Uncertainty (1/√n Decay)",
        "Career Deliveries (Log Scale)",
        "Posterior Standard Error (SE)",
    )


def build_eligibility_survival_chart(elig_df: pd.DataFrame) -> go.Figure:
    """Line chart showing player survival counts across candidate specifications."""
    bat_specs = elig_df[elig_df["role"] == "Batting"].sort_values("min_high_pressure_balls")
    bowl_specs = elig_df[elig_df["role"] == "Bowling"].sort_values("min_high_pressure_balls")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=bat_specs["min_high_pressure_balls"],
            y=bat_specs["eligible_player_count"],
            mode="lines+markers",
            line=dict(color="#38bdf8", width=2.5),
            marker=dict(size=8),
            name="Batters",
            customdata=bat_specs["specification_name"],
            hovertemplate="Threshold: %{x} HP Balls<br>Eligible Batters: %{y} (%{customdata})<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=bowl_specs["min_high_pressure_balls"],
            y=bowl_specs["eligible_player_count"],
            mode="lines+markers",
            line=dict(color="#34d399", width=2.5),
            marker=dict(size=8),
            name="Bowlers",
            customdata=bowl_specs["specification_name"],
            hovertemplate="Threshold: %{x} HP Balls<br>Eligible Bowlers: %{y} (%{customdata})<extra></extra>",
        )
    )

    fig.add_vline(x=60, line_width=1.5, line_dash="dash", line_color="#f59e0b", annotation_text="Spec 2 Primary (60 HP Balls)")

    return _apply_dark_layout(
        fig,
        "Eligibility Sensitivity: Population Retention vs High-Pressure Stringency",
        "High-Pressure Deliveries Cutoff (tau >= 0.65)",
        "Surviving Qualified Players Count",
    )


def build_pressure_phase_bar_chart(p_dist_df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing mean pressure across Powerplay, Middle, Death for Batting and Bowling."""
    phases = ["Powerplay", "Middle", "Death"]
    bat_means = []
    bowl_means = []

    for ph in phases:
        b_row = p_dist_df[p_dist_df["model"] == f"Batting_{ph}"]
        w_row = p_dist_df[p_dist_df["model"] == f"Bowling_{ph}"]
        bat_means.append(float(b_row["mean"].iloc[0]) if len(b_row) > 0 else 0.5)
        bowl_means.append(float(w_row["mean"].iloc[0]) if len(w_row) > 0 else 0.5)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=phases,
            y=bat_means,
            name="Batting Pressure",
            marker_color="#38bdf8",
            hovertemplate="Phase: %{x}<br>Batting Pressure: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=phases,
            y=bowl_means,
            name="Bowling Pressure",
            marker_color="#34d399",
            hovertemplate="Phase: %{x}<br>Bowling Pressure: %{y:.3f}<extra></extra>",
        )
    )

    fig.update_layout(barmode="group")
    return _apply_dark_layout(
        fig,
        "Situational Leverage by Match Phase (193,988 Official Deliveries)",
        "T20 Match Phase",
        "Mean Reconstructed Pressure Index",
    )
