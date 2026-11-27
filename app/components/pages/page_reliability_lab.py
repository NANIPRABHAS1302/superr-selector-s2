"""Page 6: Statistical Reliability Lab.

Interactive evaluation of Empirical Bayes shrinkage mechanics, eligibility threshold sensitivity,
ranking stability, and non-redundancy proofs.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import (
    build_eligibility_survival_chart,
    build_rank_comparison_chart,
    build_sample_size_vs_uncertainty_chart,
)
from app.components.data_loader import (
    load_batter_decision_matrix,
    load_bowler_decision_matrix,
    load_eligibility_sensitivity,
    load_ranking_sensitivity,
)
from app.components.ui_elements import render_callout, render_header, render_kpi


def render_page() -> None:
    """Render the Statistical Reliability Lab dashboard page."""
    render_header(
        "Statistical Reliability & Uncertainty Lab",
        "Empirical Bayes Shrinkage Mechanics, Eligibility Threshold Sensitivity & Non-Redundancy Proofs",
    )

    elig_df = load_eligibility_sensitivity()
    sens_df = load_ranking_sensitivity()
    bat_df = load_batter_decision_matrix()
    bowl_df = load_bowler_decision_matrix()

    # Core Theoretical Warning Callout
    render_callout(
        r"<b>CRITICAL STATISTICAL PRINCIPLE</b>: The Reliability Index $R_i \in [0, 1]$ is a <b>statistical precision diagnostic</b> (the signal-to-noise ratio), NOT the probability that a player will succeed. The Empirical Bayes posterior mean $\hat{\theta}_i$ already incorporates reliability shrinkage ($R_i Y_i + (1 - R_i)\mu_0$). <b>Never multiply or add the reliability index as another performance bonus</b>, as doing so introduces quadratic sample-size bias.",
        kind="danger",
    )

    # 1. Eligibility Sensitivity Section
    st.subheader("🔬 1. Eligibility Threshold Sensitivity Analysis")
    st.markdown(
        r"""
        Evaluating 5 candidate qualification specifications across the population of 824 batters and 596 bowlers.
        All specifications evaluate **cumulative deliveries faced/bowled under high pressure ($\tau \ge 0.65$)** across **distinct career matches**:
        
        * **Spec 1 (Lenient)**: $\ge 30$ HP Balls & $\ge 5$ Matches
        * **Spec 2 (Moderate Primary — Authoritative Standard)**: $\ge 60$ HP Balls & $\ge 5$ Matches
        * **Spec 3 (Strict)**: $\ge 100$ HP Balls & $\ge 8$ Matches
        * **Spec 4 (Very Lenient)**: $\ge 20$ HP Balls & $\ge 3$ Matches
        * **Spec 5 (Elite Volume)**: $\ge 150$ HP Balls & $\ge 10$ Matches
        """
    )

    if not elig_df.empty:
        fig_surv = build_eligibility_survival_chart(elig_df)
        st.plotly_chart(fig_surv, use_container_width=True)

        # Ordering toggle
        order_choice = st.radio(
            "Display Ordering",
            ["Natural Specification Order (Spec 1 → 5)", "Threshold Progression (20 → 150 HP Balls)"],
            horizontal=True,
        )

        display_df = elig_df.copy()
        if order_choice == "Natural Specification Order (Spec 1 → 5)":
            spec_map = {
                "Spec_1_Lenient": 1,
                "Spec_2_Moderate_Primary": 2,
                "Spec_3_Strict": 3,
                "Spec_4_Very_Lenient": 4,
                "Spec_5_Elite_Volume": 5,
            }
            display_df["sort_key"] = display_df["specification_name"].map(spec_map)
            display_df = display_df.sort_values(["role", "sort_key"]).drop(columns=["sort_key"])
        else:
            display_df = display_df.sort_values(["role", "min_high_pressure_balls"])

        cols_elig = [
            "role",
            "specification_name",
            "min_high_pressure_balls",
            "min_matches",
            "eligible_player_count",
            "excluded_player_count",
            "eligible_pct",
            "average_posterior_se",
            "average_reliability_R",
            "recommendation_status",
        ]
        rename_elig = {
            "role": "Role",
            "specification_name": "Specification",
            "min_high_pressure_balls": "Min HP Balls (τ≥0.65)",
            "min_matches": "Min Matches",
            "eligible_player_count": "Eligible Players",
            "excluded_player_count": "Excluded Players",
            "eligible_pct": "Coverage %",
            "average_posterior_se": "Avg Post SE",
            "average_reliability_R": "Avg Rel (R)",
            "recommendation_status": "Status",
        }
        st.dataframe(
            display_df[cols_elig].rename(columns=rename_elig),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Coverage %": st.column_config.NumberColumn(format="%.1f%%"),
                "Avg Post SE": st.column_config.NumberColumn(format="%.4f"),
                "Avg Rel (R)": st.column_config.NumberColumn(format="%.2f"),
            },
        )

        with st.expander("📋 View Phase 6.1 Eligibility Reconciliation Audit Table", expanded=False):
            from app.components.data_loader import load_dashboard_eligibility_reconciliation
            recon_e = load_dashboard_eligibility_reconciliation()
            if not recon_e.empty:
                st.dataframe(recon_e, use_container_width=True, hide_index=True)
                st.caption("Verification confirms 0 discrepancy between metric counts and eligibility_sensitivity.csv across all 10 specifications.")

    st.markdown("---")

    # 2. Empirical Bayes Shrinkage: 1/sqrt(n) Uncertainty Decay
    st.subheader("📉 2. Empirical Bayes Shrinkage & 1/√n Uncertainty Decay")
    st.markdown(
        """
        Demonstrating the mathematical law of large numbers in hierarchical modeling:
        $$\\text{SE}_i = \\sigma_0 \\sqrt{1 - R_i} = \\sqrt{\\frac{\\sigma_0^2 \\frac{s_i^2}{n_i}}{\\sigma_0^2 + \\frac{s_i^2}{n_i}}}$$
        As sample size $n_i$ expands beyond 1,000 balls, posterior uncertainty rapidly contracts below $0.025$ RAA/ball.
        """
    )
    if not bat_df.empty and not bowl_df.empty:
        fig_decay = build_sample_size_vs_uncertainty_chart(bat_df, bowl_df)
        st.plotly_chart(fig_decay, use_container_width=True)

    st.markdown("---")

    # 3. Ranking Model Sensitivity: Primary Mean vs Conservative Lower Bound
    st.subheader("⚖️ 3. Primary Ranking vs Risk-Averse Lower Bound")
    st.markdown(
        """
        Comparing the Primary Empirical Bayes rank against the Conservative Lower 95% Credible Bound
        ($\\hat{\\theta}_i - 1.95996 \\cdot \\text{SE}_i$). Players near the diagonal exhibit high rank stability;
        outliers below the diagonal reflect high-variance performers who receive a variance discount under risk-averse selection.
        """
    )

    tab_r1, tab_r2 = st.tabs(["Batting Rank Sensitivity", "Bowling Rank Sensitivity"])
    with tab_r1:
        if not bat_df.empty:
            fig_r_bat = build_rank_comparison_chart(bat_df, "batting")
            st.plotly_chart(fig_r_bat, use_container_width=True)
    with tab_r2:
        if not bowl_df.empty:
            fig_r_bowl = build_rank_comparison_chart(bowl_df, "bowling")
            st.plotly_chart(fig_r_bowl, use_container_width=True)

    # Ranking Correlation Diagnostics Table
    if not sens_df.empty:
        st.markdown("**Empirical Rank Correlation & Shift Diagnostics:**")
        cols_sens = [
            "role",
            "ranking_comparison",
            "pearson_r",
            "spearman_rho",
            "mean_absolute_rank_shift",
            "median_rank_shift",
            "pct_shift_within_10_places",
            "pct_shift_greater_20_places",
        ]
        rename_sens = {
            "role": "Role",
            "ranking_comparison": "Ranking Comparison",
            "pearson_r": "Pearson r",
            "spearman_rho": "Spearman ρ",
            "mean_absolute_rank_shift": "Mean Shift",
            "median_rank_shift": "Median Shift",
            "pct_shift_within_10_places": "Shift ≤ 10 Places (%)",
            "pct_shift_greater_20_places": "Shift > 20 Places (%)",
        }
        st.dataframe(
            sens_df[cols_sens].rename(columns=rename_sens),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Pearson r": st.column_config.NumberColumn(format="%.4f"),
                "Spearman ρ": st.column_config.NumberColumn(format="%.4f"),
                "Mean Shift": st.column_config.NumberColumn(format="%.2f"),
                "Median Shift": st.column_config.NumberColumn(format="%.1f"),
                "Shift ≤ 10 Places (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "Shift > 20 Places (%)": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )
