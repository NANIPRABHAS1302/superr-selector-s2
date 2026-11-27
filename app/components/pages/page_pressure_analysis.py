"""Page 5: Pressure Analysis.

Analyzes continuous match-state pressure distributions across phases,
continuous leverage weighting mechanics, and Metric A vs Metric B dynamics.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import (
    build_metric_a_vs_metric_b_chart,
    build_pressure_phase_bar_chart,
)
from app.components.data_loader import (
    load_batter_decision_matrix,
    load_bowler_decision_matrix,
    load_pressure_distribution,
    load_pressure_validation,
)
from app.components.ui_elements import render_callout, render_header, render_kpi


def render_page() -> None:
    """Render the Pressure Analysis dashboard page."""
    render_header(
        "Match-State Pressure & Leverage Analytics",
        "Continuous Sigmoid Pressure Scaling, Phase Dynamics & Execution Rate Efficiency (Metric A vs B)",
    )

    p_dist = load_pressure_distribution()
    p_val = load_pressure_validation()
    bat_df = load_batter_decision_matrix()
    bowl_df = load_bowler_decision_matrix()

    render_callout(
        r"<b>Continuous Leverage Architecture</b>: Unlike naive binary classifications that treat 0.64 and 0.65 as opposite extremes, SupeRR Selector employs a continuous sigmoid match-state pressure index $P_t \in [0.10, 1.00]$. Every ball's contextual value is weighted continuously by situational leverage ($\text{PW\_RAA}_t = P_t \times \text{RAA}_t$).",
        kind="info",
    )

    # Macro Pressure KPIs
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Batting Mean Pressure", "0.5025", "Median: 0.4998 | P95: 0.7935", "Across 193,988 official deliveries")
    with k2:
        render_kpi("Bowling Mean Pressure", "0.5140", "Median: 0.5188 | P95: 0.7675", "Across 193,988 official deliveries")
    with k3:
        render_kpi("Death Overs Batting", "0.6187", "+23.1% over middle phase", "Overs 17-20 average pressure")
    with k4:
        render_kpi("Death Overs Bowling", "0.5739", "P95: 0.8962 | Max: 1.0000", "Extreme bowling leverage environment")

    st.markdown("---")

    # Match Phase Pressure Chart
    st.subheader("⏱️ Pressure Elevation by T20 Match Phase")
    if not p_dist.empty:
        fig_bar = build_pressure_phase_bar_chart(p_dist)
        st.plotly_chart(fig_bar, use_container_width=True)

        # Macro phase distribution table
        st.markdown("**Phase-by-Phase Pressure Statistics Table:**")
        cols_show = ["model", "deliveries_count", "mean", "std", "median", "p75", "p90", "p95", "max"]
        rename_map = {
            "model": "Sub-Model / Phase",
            "deliveries_count": "Deliveries",
            "mean": "Mean Pressure",
            "std": "Std Dev",
            "median": "Median",
            "p75": "P75",
            "p90": "P90",
            "p95": "P95",
            "max": "Max Pressure",
        }
        st.dataframe(
            p_dist[cols_show].rename(columns=rename_map),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Deliveries": st.column_config.NumberColumn(format="%d"),
                "Mean Pressure": st.column_config.NumberColumn(format="%.4f"),
                "Std Dev": st.column_config.NumberColumn(format="%.4f"),
                "Median": st.column_config.NumberColumn(format="%.4f"),
                "P75": st.column_config.NumberColumn(format="%.4f"),
                "P90": st.column_config.NumberColumn(format="%.4f"),
                "P95": st.column_config.NumberColumn(format="%.4f"),
                "Max Pressure": st.column_config.NumberColumn(format="%.4f"),
            },
        )

    st.markdown("---")

    # Metric A vs Metric B Dynamics
    st.subheader("⚖️ Metric A (Per Ball) vs Metric B (Per Pressure Unit)")
    st.markdown(
        r"""
        - **Metric A ($\sum P_t \text{RAA}_t / n$)**: Measures realized pressure-weighted value generated per opportunity faced. Used as the observed mean in Bayesian shrinkage.
        - **Metric B ($\sum P_t \text{RAA}_t / \sum P_t = \text{Metric A} / \bar{P}$)**: Isolates pure tactical execution efficiency per unit of pressure, normalizing out opportunity bias from batting order positions or bowling allotments.
        """
    )

    tab_bat, tab_bowl = st.tabs(["Batting Metric A vs B", "Bowling Metric A vs B"])
    with tab_bat:
        if not bat_df.empty:
            fig_ab_bat = build_metric_a_vs_metric_b_chart(bat_df, "batting")
            st.plotly_chart(fig_ab_bat, use_container_width=True)
    with tab_bowl:
        if not bowl_df.empty:
            fig_ab_bowl = build_metric_a_vs_metric_b_chart(bowl_df, "bowling")
            st.plotly_chart(fig_ab_bowl, use_container_width=True)

    st.markdown("---")

    # Important Scientific Distinction Card
    st.subheader("💡 Clarification: Predicted-Probability Bins vs Match Pressure Phases")
    render_callout(
        "<b>Scientific Distinction</b>: Do not confuse probability calibration bins (e.g. predicted wicket probability ranges $[0.0, 0.05], [0.05, 0.10]$ from logistic models) with match-state pressure phases (Powerplay, Middle, Death). Probability bins evaluate the mathematical reliability of expected-performance surfaces, whereas match phases reflect tactical innings states and required run-rate stress.",
        kind="warning",
    )
