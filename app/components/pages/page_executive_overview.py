"""Page 1: Executive Overview.

Presents macro-level portfolio KPIs, dataset scope, population coverage, and talent distributions.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import (
    build_performance_uncertainty_chart,
    build_population_distribution_chart,
)
from app.components.data_loader import (
    load_audit_summary,
    load_batter_decision_matrix,
    load_bowler_decision_matrix,
    load_selection_summary,
)
from app.components.ui_elements import render_callout, render_header, render_kpi


def render_page() -> None:
    """Render the Executive Overview dashboard page."""
    render_header(
        "Executive Analytics Overview",
        "Macro Scope, Population Coverage & Empirical Bayes Talent Distributions | IPL & Men's T20I (2022–2026)",
    )

    summary = load_selection_summary()
    audit = load_audit_summary()
    bat_df = load_batter_decision_matrix()
    bowl_df = load_bowler_decision_matrix()

    if bat_df.empty or bowl_df.empty:
        st.error("Decision matrix data unavailable. Please verify outputs/player_selection.")
        return

    # Macro KPI Grid (6 metrics)
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    with col1:
        render_kpi("Official Deliveries", "193,988", "Standard Innings Only", "Deliveries from official IPL and Men's T20I matches 2022-2026")
    with col2:
        render_kpi("Analysis Period", "2022–2026", "5 Competition Years", "Matches played between January 2022 and early 2026")
    with col3:
        render_kpi("Total Batters", f"{len(bat_df):,}", f"{int(bat_df['primary_eligible'].sum())} Qualified (24.5%)", "Total batters faced balls in scope")
    with col4:
        render_kpi("Total Bowlers", f"{len(bowl_df):,}", f"{int(bowl_df['primary_eligible'].sum())} Qualified (30.9%)", "Total bowlers bowled balls in scope")
    with col5:
        render_kpi("Scope Exclusions", "0 Dev / 0 SO", "Strict Primary Scope", "0 developmental competitions and 0 Super Over balls included")
    with col6:
        render_kpi("Primary Standard", "Spec 2 (60 HP)", "Min 5 Matches Played", "Cumulative >=60 high-pressure deliveries (tau >= 0.65)")

    st.markdown("---")

    # Scope and Governance Callout
    render_callout(
        "<b>Rigorous Research Scope</b>: Built strictly on official IPL and ICC Men's T20I fixtures. Developmental leagues (BBL developmental, domestic minor) and Super Overs are excluded to guarantee zero sample contamination and preserve venue-par fidelity.",
        kind="info",
    )

    # Two-Column Layout for Macro Talent Distributions
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("🏏 Batting Performance Distribution")
        st.caption("Empirical Bayes Posterior Mean (pwRAA per ball) across 202 qualified batters")
        fig_bat = build_population_distribution_chart(bat_df, "batting")
        st.plotly_chart(fig_bat, use_container_width=True)

        # Decision tier distribution for Batters
        qual_bat = bat_df[bat_df["primary_eligible"]]
        tier_counts = qual_bat["decision_tier"].value_counts().reset_index()
        tier_counts.columns = ["Decision Tier", "Player Count"]
        st.markdown("**Batting Roster Tier Breakdown:**")
        st.dataframe(tier_counts, use_container_width=True, hide_index=True)

    with col_right:
        st.subheader("🎯 Bowling Performance Distribution")
        st.caption("Empirical Bayes Posterior Mean (pwRAA per ball) across 184 qualified bowlers")
        fig_bowl = build_population_distribution_chart(bowl_df, "bowling")
        st.plotly_chart(fig_bowl, use_container_width=True)

        # Decision tier distribution for Bowlers
        qual_bowl = bowl_df[bowl_df["primary_eligible"]]
        tier_counts_bowl = qual_bowl["decision_tier"].value_counts().reset_index()
        tier_counts_bowl.columns = ["Decision Tier", "Player Count"]
        st.markdown("**Bowling Roster Tier Breakdown:**")
        st.dataframe(tier_counts_bowl, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Macro Funnel Scatter Previews
    st.subheader("📊 Performance vs Uncertainty (Funnel Convergence)")
    tab1, tab2 = st.tabs(["Batting Funnel", "Bowling Funnel"])
    with tab1:
        fig_f1 = build_performance_uncertainty_chart(bat_df, "batting")
        st.plotly_chart(fig_f1, use_container_width=True)
    with tab2:
        fig_f2 = build_performance_uncertainty_chart(bowl_df, "bowling")
        st.plotly_chart(fig_f2, use_container_width=True)
