"""Page 7: Research Methodology.

Details the complete 11-stage analytical framework, mathematical formulations,
and official Phase 5.1 scientific limitations.
"""

from __future__ import annotations

import streamlit as st

from app.components.data_loader import load_expected_baseline_comparison
from app.components.ui_elements import render_callout, render_header


def render_page() -> None:
    """Render the Research Methodology dashboard page."""
    render_header(
        "Research Methodology & Validation Framework",
        "Scientific Principles, Mathematical Formulations & Phase 5.1 Audit Findings",
    )

    # Official Phase 5.1 Limitations Card
    render_callout(
        r"""
        <b>OFFICIAL PHASE 5.1 SCIENTIFIC AUDIT LIMITATIONS</b>:
        <ul style="margin: 6px 0 0 0; padding-left: 20px;">
            <li><b>Conditional Empirical Bayes Intervals</b>: Credible intervals condition on point-estimated hyperparameters ($\hat{\mu}_0, \hat{\tau}^2$), slightly underestimating unconditional posterior variance by ~2% to 2.5%.</li>
            <li><b>Sample Eligibility Stringency</b>: Spec 2 ($\ge 60$ cumulative HP balls & $\ge 5$ matches) prioritizes statistical stability over short-sample volume. Highly talented emerging players with fewer than 60 HP balls are cataloged under Subthreshold tiers.</li>
            <li><b>Predictive Incrementalism</b>: Expected-performance models achieve modest predictive improvements (+1.74% $R^2$ in batting, +1.87% $R^2$ in bowling) over strong Format $\times$ Phase baseline heuristics, reflecting the high intrinsic stochasticity of ball-by-ball cricket.</li>
            <li><b>Model Dependence</b>: Contextual rankings reflect ability relative to the specific venue-par, pressure, and dismissal-cost surfaces developed herein and should be combined with qualitative tactical scouting.</li>
        </ul>
        """,
        kind="warning",
    )

    st.markdown("---")

    # 11-Stage Analytical Architecture
    st.subheader("🏛️ The 11-Stage Analytical Architecture")

    stages = [
        ("Stage 1: Dataset Auditing", "Exhaustive verification of raw feeds, identifying Super Over matches (including missing BBB matches 13613, 21176, 28962), extras anomalies, and primary key constraints."),
        ("Stage 2: Canonical Data Cleaning", "Establishing verified player identity mapping (`player_identity_map.csv`) with zero homonym merging, DLS revised overs interpretation, and legal vs illegal delivery classification."),
        ("Stage 3: Official IPL & Men's T20I Scope", "Isolating exactly 193,988 standard-innings deliveries from 883 official matches (2022–2026), eliminating developmental fixtures and Super Overs."),
        ("Stage 4: Match-State Reconstruction", "Deriving instantaneous match context on every ball: cumulative score, wickets remaining, balls remaining, required run rate, and 3-tier phase partition (Powerplay, Middle, Death)."),
        ("Stage 5: Venue-Par Estimation", "Constructing Empirical Bayes shrunk venue-par run rates with Leave-One-Out match-level isolation to eliminate self-scoring contamination."),
        ("Stage 6: Dual Pressure Engine", "Implementing asymmetric continuous sigmoid pressure indices for batters and bowlers, scaling from 0.10 to 1.00 based on run-rate stress and resource exhaustion."),
        ("Stage 7: Expected Performance Modelling", "Training situational Ridge regressors (for runs) and Logistic classifiers (for wickets) via strictly match-level 5-fold GroupKFold cross-validation."),
        ("Stage 8: Contextual Runs Above Average (RAA)", "Valuing deliveries non-zero-sum: scoring RAA minus dynamic resource dismissal cost for batters; run suppression plus wicket credit for bowlers."),
        ("Stage 9: Empirical Bayes Reliability", "Applying Normal-Normal conjugate partial pooling with DerSimonian-Laird random effects estimation, shrinking noisy individual rates toward empirical priors (+0.0157 for batters, -0.0157 for bowlers)."),
        ("Stage 10: Player Selection & Decision Matrix", "Establishing Spec 2 (60 HP balls, 5 matches) primary standard, assigning unique ordinal primary ranks, conservative lower-bound ranks, and 4 actionable decision tiers."),
        ("Stage 11: Scientific Audit & Validation", "Independent verification of prior consistency, reconciliation of bowler counts (184 machine vs 211 doc typo), verification of cumulative exposures, and out-of-fold baseline validation."),
    ]

    for title, desc in stages:
        with st.expander(f"🔹 {title}", expanded=False):
            st.markdown(desc)

    st.markdown("---")

    # Out-of-fold Baseline Validation Section
    st.subheader("📊 Strictly Out-of-Fold Expected Model Baselines")
    st.markdown(
        """
        To guarantee zero data leakage, all expected-performance surfaces and comparative baselines
        were trained and validated across 5-fold match-level `GroupKFold` splits across all 193,988 official deliveries.
        """
    )

    # Dedicated Callout Clarifying Prevalence vs Baseline Brier vs Model Brier
    render_callout(
        r"""
        <b>CRITICAL SCIENTIFIC DISTINCTION — WICKET METRIC ACCOUNTING</b>:
        <ul style="margin: 6px 0 0 0; padding-left: 20px;">
            <li><b>Observed Event Prevalence (Base Rate)</b>: The raw empirical frequency of dismissals across 193,988 deliveries: <b>5.26%</b> for batting (10,211 dismissals) and <b>5.10%</b> for bowling (9,899 bowler-credited wickets). This is an event prevalence, NOT a Brier score.</li>
            <li><b>Global Constant Baseline Brier Score</b>: The theoretical MSE of predicting the constant mean probability for every delivery: <b>0.04988</b> for batting ($p(1-p)$) and <b>0.04843</b> for bowling.</li>
            <li><b>Out-of-Fold Model Brier Score</b>: The out-of-fold probability error of the situational logistic classifier: <b>0.04954</b> for batting (+0.68% Brier Skill Score) and <b>0.04816</b> for bowling (+0.55% Brier Skill Score).</li>
        </ul>
        """,
        kind="info",
    )

    baseline_df = load_expected_baseline_comparison()
    if not baseline_df.empty:
        tab_runs, tab_wkts, tab_audit = st.tabs(["Expected Runs Models (Ridge)", "Wicket Risk Models (Logistic)", "📋 Metric Reconciliation Table"])

        with tab_runs:
            runs_df = baseline_df[baseline_df["target_type"] == "Runs"].copy()
            cols_r = ["role", "model_name", "mae", "rmse", "r2_score", "mae_skill_score_pct", "rmse_skill_score_pct"]
            rename_r = {
                "role": "Role",
                "model_name": "Model / Baseline",
                "mae": "MAE",
                "rmse": "RMSE",
                "r2_score": "R² Score",
                "mae_skill_score_pct": "MAE Skill Score (%)",
                "rmse_skill_score_pct": "RMSE Skill Score (%)",
            }
            st.dataframe(
                runs_df[cols_r].rename(columns=rename_r),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "MAE": st.column_config.NumberColumn(format="%.4f"),
                    "RMSE": st.column_config.NumberColumn(format="%.4f"),
                    "R² Score": st.column_config.NumberColumn(format="%.4f"),
                    "MAE Skill Score (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                    "RMSE Skill Score (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                },
            )

        with tab_wkts:
            wkts_df = baseline_df[baseline_df["target_type"] == "Wickets"].copy()
            cols_w = ["role", "model_name", "brier_score", "log_loss", "brier_skill_score_pct", "logloss_skill_score_pct"]
            rename_w = {
                "role": "Role",
                "model_name": "Model / Baseline",
                "brier_score": "Brier Score",
                "log_loss": "Log Loss",
                "brier_skill_score_pct": "Brier Skill Score (%)",
                "logloss_skill_score_pct": "LogLoss Skill Score (%)",
            }
            st.dataframe(
                wkts_df[cols_w].rename(columns=rename_w),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Brier Score": st.column_config.NumberColumn(format="%.5f"),
                    "Log Loss": st.column_config.NumberColumn(format="%.5f"),
                    "Brier Skill Score (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                    "LogLoss Skill Score (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                },
            )

        with tab_audit:
            from app.components.data_loader import load_dashboard_metric_reconciliation
            recon_m = load_dashboard_metric_reconciliation()
            if not recon_m.empty:
                st.dataframe(recon_m, use_container_width=True, hide_index=True)
                st.caption("Phase 6.1 reconciliation table reconciling event prevalence, baseline Brier scores, and model performance.")
