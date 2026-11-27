"""Page 4: Player Intelligence Profile.

Comprehensive single-player deep-dive evaluating performance under pressure,
statistical reliability, uncertainty intervals, and format exposure breakdown.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components.charts import (
    THEME_BG,
    THEME_GRID,
    THEME_PAPER,
    THEME_TEXT,
    _apply_dark_layout,
    build_population_distribution_chart,
)
from app.components.data_loader import (
    load_batter_decision_matrix,
    load_batter_phase_breakdown,
    load_bowler_decision_matrix,
    load_bowler_phase_breakdown,
)
from app.components.ui_elements import render_callout, render_header, render_kpi, tier_badge_html


def _build_player_ci_chart(row: pd.Series, role: str) -> go.Figure:
    """Render a dedicated horizontal Credible Interval bar chart for the selected player."""
    post_m = float(row["bayesian_posterior_mean"])
    ci_l = float(row["ci_95_lower"])
    ci_u = float(row["ci_95_upper"])
    obs_y = float(row["metric_a_per_delivery"])
    color_accent = "#38bdf8" if "bat" in role.lower() else "#34d399"
    pname = row["player_name"]

    fig = go.Figure()

    # Credible Interval horizontal bar
    fig.add_trace(
        go.Scatter(
            x=[post_m],
            y=[pname],
            mode="markers",
            marker=dict(size=14, color=color_accent, symbol="circle"),
            error_x=dict(
                type="data",
                symmetric=False,
                array=[ci_u - post_m],
                arrayminus=[post_m - ci_l],
                color=color_accent,
                thickness=4,
                width=10,
            ),
            name="Posterior Mean (95% CI)",
            hovertemplate=(
                f"<b>{pname}</b><br>"
                f"Posterior Mean: {post_m:+.4f}<br>"
                f"95% CI: [{ci_l:+.4f}, {ci_u:+.4f}]<extra></extra>"
            ),
        )
    )

    # Observed Mean point (un-shrunk)
    fig.add_trace(
        go.Scatter(
            x=[obs_y],
            y=[pname],
            mode="markers",
            marker=dict(size=11, color="#f59e0b", symbol="diamond"),
            name=f"Observed Mean Y ({obs_y:+.4f})",
            hovertemplate=f"Raw Observed Mean Y: {obs_y:+.4f}<extra></extra>",
        )
    )

    # League Baseline 0.0
    fig.add_vline(x=0.0, line_width=1.5, line_dash="dash", line_color="#ef4444", annotation_text="Baseline (0.0 RAA/b)")

    fig.update_layout(height=200, margin=dict(l=80, r=40, t=40, b=40))
    return _apply_dark_layout(
        fig,
        f"{pname} — Posterior Mean vs 95% Credible Interval",
        "Contextual Runs Above Average per Ball (RAA/ball)",
        "",
    )


def render_page() -> None:
    """Render the Player Intelligence Profile page."""
    render_header(
        "Player Intelligence Profile",
        "Deep-Dive Contextual Ability, Bayesian Shrinkage Diagnostics & Uncertainty Intervals",
    )

    bat_df = load_batter_decision_matrix()
    bowl_df = load_bowler_decision_matrix()

    col_role, col_player = st.columns([1, 3])
    with col_role:
        role_choice = st.radio("Select Role", ["Batter", "Bowler"], horizontal=True)

    df_active = bat_df if role_choice == "Batter" else bowl_df
    player_names = sorted(df_active["player_name"].unique().tolist())

    with col_player:
        default_index = 0
        # Set intelligent default star players
        if role_choice == "Batter" and "Suryakumar Yadav" in player_names:
            default_index = player_names.index("Suryakumar Yadav")
        elif role_choice == "Bowler" and "Jasprit Bumrah" in player_names:
            default_index = player_names.index("Jasprit Bumrah")

        selected_player = st.selectbox("Select Player", player_names, index=default_index)

    p_row = df_active[df_active["player_name"] == selected_player].iloc[0]

    # Player Header Identity Card
    st.markdown(
        f"""
        <div style="background: #131d31; border: 1px solid #1e293b; border-radius: 10px; padding: 18px 24px; margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h2 style="margin: 0; color: #f8fafc; font-size: 24px;">{p_row['player_name']} <span style="font-size: 14px; color: #64748b;">(ID: {p_row['player_id']})</span></h2>
                    <p style="margin: 4px 0 0 0; color: #94a3b8; font-size: 13px;">Role: <b>{p_row['role']}</b> | Format: <b>{p_row['format_exposure_type']}</b></p>
                </div>
                <div>
                    {tier_badge_html(p_row['decision_tier'])}
                    <span style="display: inline-block; padding: 4px 10px; border-radius: 6px; font-size: 11px; font-weight: 600; background: {'rgba(52, 211, 153, 0.15)' if p_row['primary_eligible'] else 'rgba(239, 68, 68, 0.15)'}; color: {'#34d399' if p_row['primary_eligible'] else '#f87171'}; border: 1px solid {'rgba(52, 211, 153, 0.4)' if p_row['primary_eligible'] else 'rgba(239, 68, 68, 0.4)'};">
                        {'QUALIFIED (SPEC 2)' if p_row['primary_eligible'] else 'DISQUALIFIED / SUBTHRESHOLD'}
                    </span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not p_row["primary_eligible"]:
        render_callout(
            f"<b>Sample Size Warning</b>: This player has not met the primary qualification standard (Spec 2: $\\ge 60$ cumulative high-pressure balls & $\\ge 5$ matches). Reason: <code>{p_row['eligibility_status']}</code>. Posterior metrics are shrunk heavily toward the empirical population prior.",
            kind="warning",
        )

    # Top KPI Matrix (8 metrics across two rows)
    st.subheader("📊 Key Analytical Metrics")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        prank_str = f"#{int(p_row['primary_rank'])}" if pd.notna(p_row['primary_rank']) else "Unranked"
        render_kpi("Primary Rank", prank_str, "By Posterior Mean (θ̂)")
    with k2:
        lrank_str = f"#{int(p_row['lower_bound_rank'])}" if pd.notna(p_row['lower_bound_rank']) else "Unranked"
        render_kpi("Conservative Rank", lrank_str, "By Lower 95% Credible Bound")
    with k3:
        render_kpi("Reliability Index (R)", f"{p_row['reliability_index_R']:.2f}", f"Shrinkage B: {p_row['shrinkage_factor_B']:.2f}")
    with k4:
        render_kpi("Posterior Mean (θ̂)", f"{p_row['bayesian_posterior_mean']:+.4f}", "Runs Above Average / Ball")

    deliv_col = "deliveries_faced" if role_choice == "Batter" else "deliveries_bowled"
    k5, k6, k7, k8 = st.columns(4)
    with k5:
        render_kpi("Career Matches", f"{int(p_row['matches_played']):,}", f"IPL: {int(p_row['ipl_matches'])} | T20I: {int(p_row['t20i_matches'])}")
    with k6:
        render_kpi("Total Deliveries", f"{int(p_row[deliv_col]):,}", f"Legal: {int(p_row['legal_balls_faced' if role_choice == 'Batter' else 'legal_balls_bowled']):,}")
    with k7:
        render_kpi("High-Pressure Balls", f"{int(p_row['high_pressure_deliveries']):,}", f"Mean Pressure: {p_row['mean_pressure_exposure']:.3f}")
    with k8:
        ci_str = f"[{p_row['ci_95_lower']:+.4f}, {p_row['ci_95_upper']:+.4f}]"
        render_kpi("95% Credible Interval", ci_str, f"Posterior SE: {p_row['posterior_standard_error']:.4f}")

    st.markdown("---")

    # Credible Interval Bar Chart
    st.subheader("🎯 Statistical Uncertainty & Shrinkage Visualization")
    fig_ci = _build_player_ci_chart(p_row, role_choice)
    st.plotly_chart(fig_ci, use_container_width=True)

    # Population Standings
    col_dist, col_trad = st.columns(2)
    with col_dist:
        st.subheader("🌐 Population Distribution Positioning")
        fig_dist = build_population_distribution_chart(
            df_active,
            role_choice,
            highlight_val=float(p_row["bayesian_posterior_mean"]),
            player_name=p_row["player_name"],
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    with col_trad:
        st.subheader("🏏 Traditional vs Contextual Performance")
        if role_choice == "Batter":
            trad_data = {
                "Metric": ["Actual Runs Scored", "Expected Runs", "Scoring RAA", "Dismissals", "Dismissal Cost (RAA)", "Strike Rate", "Metric A (pwRAA/b)", "Metric B (pwRAA/P)"],
                "Value": [
                    f"{int(p_row['actual_batter_runs_sum']):,}",
                    f"{p_row['expected_batter_runs_sum']:,.1f}",
                    f"{p_row['scoring_raa_sum']:+,.1f}",
                    f"{int(p_row['strikers_dismissed_count']):,}",
                    f"{p_row['dismissal_cost_sum']:+,.1f}",
                    f"{p_row['striker_strike_rate']:.2f}",
                    f"{p_row['metric_a_per_delivery']:+.4f}",
                    f"{p_row['metric_b_per_pressure_unit']:+.4f}",
                ],
            }
        else:
            trad_data = {
                "Metric": ["Actual Runs Conceded", "Expected Runs Conceded", "Suppression RAA", "Wickets Credited", "Wicket Credit Value (RAA)", "Economy Rate", "Metric A (pwRAA/b)", "Metric B (pwRAA/P)"],
                "Value": [
                    f"{int(p_row['actual_runs_conceded_sum']):,}",
                    f"{p_row['expected_runs_conceded_sum']:,.1f}",
                    f"{p_row['suppression_raa_sum']:+,.1f}",
                    f"{int(p_row['bowler_credited_wickets_count']):,}",
                    f"{p_row['wicket_credit_sum']:+,.1f}",
                    f"{p_row['bowler_economy_rate']:.2f}",
                    f"{p_row['metric_a_per_delivery']:+.4f}",
                    f"{p_row['metric_b_per_pressure_unit']:+.4f}",
                ],
            }
        st.dataframe(pd.DataFrame(trad_data), use_container_width=True, hide_index=True)

    # Format Exposure Breakdown
    st.markdown("---")
    st.subheader("🌍 Competition Format Breakdown (IPL vs Men's T20I)")
    fmt_breakdown = pd.DataFrame([
        {
            "Format": "Indian Premier League (IPL)",
            "Matches": int(p_row["ipl_matches"]),
            "Deliveries": int(p_row["ipl_deliveries"]),
            "High-Pressure Deliveries (tau >= 0.65)": int(p_row["ipl_hp_deliveries"]),
            "HP Ratio (%)": f"{(p_row['ipl_hp_deliveries'] / p_row['ipl_deliveries'] * 100.0 if p_row['ipl_deliveries'] > 0 else 0.0):.1f}%",
        },
        {
            "Format": "Men's T20 Internationals (T20I)",
            "Matches": int(p_row["t20i_matches"]),
            "Deliveries": int(p_row["t20i_deliveries"]),
            "High-Pressure Deliveries (tau >= 0.65)": int(p_row["t20i_hp_deliveries"]),
            "HP Ratio (%)": f"{(p_row['t20i_hp_deliveries'] / p_row['t20i_deliveries'] * 100.0 if p_row['t20i_deliveries'] > 0 else 0.0):.1f}%",
        },
        {
            "Format": "Total Official Combined",
            "Matches": int(p_row["matches_played"]),
            "Deliveries": int(p_row[deliv_col]),
            "High-Pressure Deliveries (tau >= 0.65)": int(p_row["high_pressure_deliveries"]),
            "HP Ratio (%)": f"{(p_row['high_pressure_deliveries'] / p_row[deliv_col] * 100.0 if p_row[deliv_col] > 0 else 0.0):.1f}%",
        },
    ])
    st.dataframe(fmt_breakdown, use_container_width=True, hide_index=True)

    # Innings Phase Breakdown (Actual Delivery-Level Data)
    st.markdown("---")
    st.subheader("⏱️ Innings Phase Performance Breakdown (Powerplay vs Middle vs Death)")
    st.markdown(
        """
        Aggregated strictly from **actual delivery-level ball-by-ball records** across official matches.
        Unavailable metrics are explicitly distinguished from zero values (e.g., zero exposure vs 0.00 performance).
        """
    )

    phase_df = load_batter_phase_breakdown() if role_choice == "Batter" else load_bowler_phase_breakdown()
    player_phase = phase_df[phase_df["player_id"] == p_row["player_id"]].copy()

    canonical_phases = ["Powerplay", "Middle", "Death"]
    phase_rows = []

    for ph in canonical_phases:
        match_ph = player_phase[player_phase["innings_phase"] == ph]
        if not match_ph.empty:
            pr = match_ph.iloc[0]
            if role_choice == "Batter":
                delivs = int(pr["deliveries_faced"])
                legal_b = int(pr["legal_balls_faced"])
                runs = int(pr["actual_batter_runs"])
                hp_delivs = int(pr["high_pressure_deliveries"])
                sr_val = f"{pr['strike_rate']:.2f}" if pd.notna(pr["strike_rate"]) else "Unavailable"
                metric_a = f"{pr['metric_a_phase']:+.4f}" if pd.notna(pr["metric_a_phase"]) else "Unavailable"
                phase_rows.append({
                    "Innings Phase": f"{ph} ({'Overs 1-6' if ph == 'Powerplay' else 'Overs 7-16' if ph == 'Middle' else 'Overs 17-20'})",
                    "Deliveries Faced": f"{delivs:,}",
                    "Legal Balls": f"{legal_b:,}",
                    "Runs Scored": f"{runs:,}",
                    "Strike Rate": sr_val,
                    "High-Pressure Deliveries (τ≥0.65)": f"{hp_delivs:,}",
                    "Metric A (pwRAA/b)": metric_a,
                })
            else:
                delivs = int(pr["deliveries_bowled"])
                legal_b = int(pr["legal_balls_bowled"])
                runs_con = int(pr["actual_runs_conceded"])
                wkts = int(pr["bowler_wickets"])
                hp_delivs = int(pr["high_pressure_deliveries"])
                econ_val = f"{pr['economy_rate']:.2f}" if pd.notna(pr["economy_rate"]) else "Unavailable"
                metric_a = f"{pr['metric_a_phase']:+.4f}" if pd.notna(pr["metric_a_phase"]) else "Unavailable"
                phase_rows.append({
                    "Innings Phase": f"{ph} ({'Overs 1-6' if ph == 'Powerplay' else 'Overs 7-16' if ph == 'Middle' else 'Overs 17-20'})",
                    "Deliveries Bowled": f"{delivs:,}",
                    "Legal Balls": f"{legal_b:,}",
                    "Runs Conceded": f"{runs_con:,}",
                    "Wickets Taken": f"{wkts:,}",
                    "Economy Rate": econ_val,
                    "High-Pressure Deliveries (τ≥0.65)": f"{hp_delivs:,}",
                    "Metric A (pwRAA/b)": metric_a,
                })
        else:
            # Explicitly mark unavailable vs zero
            if role_choice == "Batter":
                phase_rows.append({
                    "Innings Phase": f"{ph} ({'Overs 1-6' if ph == 'Powerplay' else 'Overs 7-16' if ph == 'Middle' else 'Overs 17-20'})",
                    "Deliveries Faced": "0 (No exposure)",
                    "Legal Balls": "0",
                    "Runs Scored": "0",
                    "Strike Rate": "Unavailable (0 balls faced)",
                    "High-Pressure Deliveries (τ≥0.65)": "0",
                    "Metric A (pwRAA/b)": "Unavailable (No exposure)",
                })
            else:
                phase_rows.append({
                    "Innings Phase": f"{ph} ({'Overs 1-6' if ph == 'Powerplay' else 'Overs 7-16' if ph == 'Middle' else 'Overs 17-20'})",
                    "Deliveries Bowled": "0 (No exposure)",
                    "Legal Balls": "0",
                    "Runs Conceded": "0",
                    "Wickets Taken": "0",
                    "Economy Rate": "Unavailable (0 balls bowled)",
                    "High-Pressure Deliveries (τ≥0.65)": "0",
                    "Metric A (pwRAA/b)": "Unavailable (No exposure)",
                })

    st.dataframe(pd.DataFrame(phase_rows), use_container_width=True, hide_index=True)
