"""Page 3: Bowler Reliability Leaderboard.

Interactive, multi-criteria leaderboard for bowling contextual performance and run suppression under pressure.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import build_performance_uncertainty_chart
from app.components.data_loader import load_bowler_decision_matrix
from app.components.ui_elements import render_callout, render_header, render_kpi


def render_page() -> None:
    """Render the Bowler Reliability Leaderboard page."""
    render_header(
        "Bowler Reliability Leaderboard",
        "Empirical Bayes Run Suppression & Wicket Taking Under Pressure | Verified Primary Standard",
    )

    df_raw = load_bowler_decision_matrix()
    if df_raw.empty:
        st.error("Bowler decision matrix is empty or unavailable.")
        return

    render_callout(
        "<b>Interpretation Rule</b>: In the SupeRR Selector framework, positive bowling contribution (+RAA) signifies above-average performance (suppressing runs below expectation and taking wickets above baseline probability). High values represent elite economy and wicket strike capacity.",
        kind="info",
    )

    # Filter Section
    with st.expander("🔍 Filter & Search Criteria", expanded=True):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            search_query = st.text_input("Search Bowler Name", placeholder="e.g. Bumrah, Narine, Rashid, Kuldeep")
        with col2:
            elig_choice = st.selectbox(
                "Qualification Scope",
                ["Qualified Only (Spec 2: HP≥60, M≥5)", "Disqualified / Subthreshold Only", "All Players (596)"],
                index=0,
            )
        with col3:
            format_choices = ["All Formats"] + sorted(df_raw["format_exposure_type"].unique().tolist())
            format_filter = st.selectbox("Format Exposure", format_choices, index=0)
        with col4:
            tier_choices = sorted(df_raw["decision_tier"].unique().tolist())
            selected_tiers = st.multiselect("Decision Tiers", tier_choices, default=tier_choices)

    # Apply Filters
    df = df_raw.copy()

    if elig_choice == "Qualified Only (Spec 2: HP≥60, M≥5)":
        df = df[df["primary_eligible"] == True]
    elif elig_choice == "Disqualified / Subthreshold Only":
        df = df[df["primary_eligible"] == False]

    if format_filter != "All Formats":
        df = df[df["format_exposure_type"] == format_filter]

    if selected_tiers:
        df = df[df["decision_tier"].isin(selected_tiers)]

    if search_query.strip():
        df = df[df["player_name"].str.contains(search_query.strip(), case=False, na=False)]

    # Sorting Controls
    col_sort1, col_sort2, col_down = st.columns([3, 2, 2])
    with col_sort1:
        sort_by = st.selectbox(
            "Sort Order",
            [
                "Primary Rank (Posterior Mean)",
                "Conservative Rank (Lower 95% Bound)",
                "Metric A (Per Delivery pwRAA)",
                "Metric B (Per Pressure Unit pwRAA)",
                "Economy Rate",
                "Wickets Credited",
                "Total Deliveries Bowled",
                "High-Pressure Deliveries",
            ],
            index=0,
        )
    with col_sort2:
        sort_asc = st.radio("Direction", ["Descending (Best First)", "Ascending"], horizontal=True, index=0) == "Ascending"

    sort_col_map = {
        "Primary Rank (Posterior Mean)": ("primary_rank", not sort_asc),
        "Conservative Rank (Lower 95% Bound)": ("lower_bound_rank", not sort_asc),
        "Metric A (Per Delivery pwRAA)": ("metric_a_per_delivery", sort_asc),
        "Metric B (Per Pressure Unit pwRAA)": ("metric_b_per_pressure_unit", sort_asc),
        "Economy Rate": ("bowler_economy_rate", not sort_asc),
        "Wickets Credited": ("bowler_credited_wickets_count", sort_asc),
        "Total Deliveries Bowled": ("deliveries_bowled", sort_asc),
        "High-Pressure Deliveries": ("high_pressure_deliveries", sort_asc),
    }
    col_target, ascending_order = sort_col_map[sort_by]
    df = df.sort_values(by=col_target, ascending=ascending_order, na_position="last")

    with col_down:
        st.write("")
        st.write("")
        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Filtered CSV",
            data=csv_data,
            file_name="bowler_reliability_leaderboard_filtered.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # Leaderboard Summary KPIs
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        render_kpi("Showing Bowlers", f"{len(df):,}", f"Out of {len(df_raw)} Bowlers")
    with kpi2:
        top_name = df.iloc[0]["player_name"] if len(df) > 0 else "None"
        render_kpi("Current Top Ranked", top_name, f"Rank #1 in Selection")
    with kpi3:
        avg_post = df["bayesian_posterior_mean"].mean() if len(df) > 0 else 0.0
        render_kpi("Mean Posterior", f"{avg_post:+.4f}", "RAA / Ball")
    with kpi4:
        avg_hp = df["high_pressure_deliveries"].mean() if len(df) > 0 else 0.0
        render_kpi("Avg HP Deliveries", f"{avg_hp:.1f}", "Balls Bowled (tau >= 0.65)")

    # Data Table Display
    display_cols = [
        "primary_rank",
        "player_name",
        "matches_played",
        "deliveries_bowled",
        "high_pressure_deliveries",
        "bowler_credited_wickets_count",
        "bowler_economy_rate",
        "metric_a_per_delivery",
        "metric_b_per_pressure_unit",
        "bayesian_posterior_mean",
        "posterior_standard_error",
        "ci_95_lower",
        "ci_95_upper",
        "reliability_index_R",
        "lower_bound_rank",
        "format_exposure_type",
        "decision_tier",
    ]

    rename_dict = {
        "primary_rank": "Rank",
        "player_name": "Bowler Name",
        "matches_played": "Matches",
        "deliveries_bowled": "Balls Bowled",
        "high_pressure_deliveries": "HP Balls",
        "bowler_credited_wickets_count": "Wickets",
        "bowler_economy_rate": "Economy",
        "metric_a_per_delivery": "Metric A (pwRAA/b)",
        "metric_b_per_pressure_unit": "Metric B (pwRAA/P)",
        "bayesian_posterior_mean": "Post Mean (θ̂)",
        "posterior_standard_error": "Post SE",
        "ci_95_lower": "95% CI Lower",
        "ci_95_upper": "95% CI Upper",
        "reliability_index_R": "Rel Index (R)",
        "lower_bound_rank": "Lower Bound Rank",
        "format_exposure_type": "Format Exposure",
        "decision_tier": "Roster Tier",
    }

    st.dataframe(
        df[display_cols].rename(columns=rename_dict),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Rank": st.column_config.NumberColumn(format="%d"),
            "Economy": st.column_config.NumberColumn(format="%.2f"),
            "Wickets": st.column_config.NumberColumn(format="%d"),
            "Metric A (pwRAA/b)": st.column_config.NumberColumn(format="%+.4f"),
            "Metric B (pwRAA/P)": st.column_config.NumberColumn(format="%+.4f"),
            "Post Mean (θ̂)": st.column_config.NumberColumn(format="%+.4f"),
            "Post SE": st.column_config.NumberColumn(format="%.4f"),
            "95% CI Lower": st.column_config.NumberColumn(format="%+.4f"),
            "95% CI Upper": st.column_config.NumberColumn(format="%+.4f"),
            "Rel Index (R)": st.column_config.NumberColumn(format="%.2f"),
            "Lower Bound Rank": st.column_config.NumberColumn(format="%d"),
        },
    )

    st.markdown("---")

    # Interactive Funnel Plot for Current Selection
    st.subheader("📈 Uncertainty Funnel for Current Bowling Selection")
    fig_subset = build_performance_uncertainty_chart(df, "bowling")
    st.plotly_chart(fig_subset, use_container_width=True)
