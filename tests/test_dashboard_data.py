"""Automated test suite for SupeRR Selector War Room Dashboard Data & Components.

Verifies:
1. Complete loading and schema integrity of all required authoritative Phase 5 / 5.1 artifacts.
2. Filtering, searching, and sorting operations produce expected subsets without exceptions.
3. Safe handling of empty filter results and missing values.
4. Plotly chart builder functions return valid, fully constructed figures.
5. Strict alignment with Phase 5 verified counts and zero data fabrication.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from app.components import charts, data_loader


# -----------------------------------------------------------------------------
# 1. Artifact Loading & Schema Integrity Tests
# -----------------------------------------------------------------------------

def test_load_batter_decision_matrix():
    """Verify authoritative batter decision matrix loads with exact row count and schema."""
    df = data_loader.load_batter_decision_matrix()
    assert len(df) == 824, f"Expected 824 batters, got {len(df)}"
    assert df["primary_eligible"].sum() == 202, f"Expected 202 qualified batters, got {df['primary_eligible'].sum()}"
    assert "bayesian_posterior_mean" in df.columns
    assert "primary_rank" in df.columns
    assert "lower_bound_rank" in df.columns
    assert "reliability_index_R" in df.columns
    assert "decision_tier" in df.columns


def test_load_bowler_decision_matrix():
    """Verify authoritative bowler decision matrix loads with exact row count and schema."""
    df = data_loader.load_bowler_decision_matrix()
    assert len(df) == 596, f"Expected 596 bowlers, got {len(df)}"
    assert df["primary_eligible"].sum() == 184, f"Expected 184 qualified bowlers, got {df['primary_eligible'].sum()}"
    assert "bayesian_posterior_mean" in df.columns
    assert "primary_rank" in df.columns
    assert "lower_bound_rank" in df.columns
    assert "bowler_economy_rate" in df.columns


def test_load_all_supplementary_datasets():
    """Verify all sensitivity, format, pressure, and audit summaries load cleanly."""
    elig_df = data_loader.load_eligibility_sensitivity()
    assert len(elig_df) == 10

    sens_df = data_loader.load_ranking_sensitivity()
    assert len(sens_df) == 6

    fmt_df = data_loader.load_format_comparison()
    assert len(fmt_df) == 2

    p_dist = data_loader.load_pressure_distribution()
    assert len(p_dist) == 8

    p_val = data_loader.load_pressure_validation()
    assert len(p_val) == 14

    sel_sum = data_loader.load_selection_summary()
    assert "pipeline_phase" in sel_sum
    assert sel_sum["scope"]["total_official_deliveries"] == 193988

    audit_sum = data_loader.load_audit_summary()
    assert audit_sum["final_decision"] == "B. READY WITH DOCUMENTED LIMITATIONS"


# -----------------------------------------------------------------------------
# 2. Filter & Search Logic Tests
# -----------------------------------------------------------------------------

def test_filtering_and_search_operations():
    """Verify player filtering and search work correctly."""
    bat_df = data_loader.load_batter_decision_matrix()

    # Search for specific player
    surya = bat_df[bat_df["player_name"].str.contains("Suryakumar", case=False, na=False)]
    assert len(surya) == 1
    assert surya.iloc[0]["player_id"] == 1699

    # Filter by format exposure
    both_fmt = bat_df[bat_df["format_exposure_type"] == "Both_IPL_and_T20I"]
    assert len(both_fmt) == 182

    # Filter by decision tier
    tier1 = bat_df[bat_df["decision_tier"] == "Tier_1_Elite_Reliable"]
    assert len(tier1) == 14


def test_empty_filter_safety():
    """Verify filtering on non-existent criteria yields an empty DataFrame without errors."""
    bat_df = data_loader.load_batter_decision_matrix()
    empty_df = bat_df[bat_df["player_name"] == "NonExistentPlayer12345"]
    assert len(empty_df) == 0


def test_disqualified_players_rank_handling():
    """Verify disqualified players have NaN ranks and sorting puts them last."""
    bat_df = data_loader.load_batter_decision_matrix()
    disqual = bat_df[~bat_df["primary_eligible"]]
    assert disqual["primary_rank"].isna().all()

    sorted_df = bat_df.sort_values(by="primary_rank", ascending=True, na_position="last")
    # First 202 rows should have non-null ranks
    assert sorted_df.iloc[:202]["primary_rank"].notna().all()
    # Remaining 622 rows should have NaN ranks
    assert sorted_df.iloc[202:]["primary_rank"].isna().all()


# -----------------------------------------------------------------------------
# 3. Chart Generation Tests
# -----------------------------------------------------------------------------

def test_chart_builders_return_valid_figures():
    """Verify each Plotly chart builder produces a valid Figure without exceptions."""
    bat_df = data_loader.load_batter_decision_matrix()
    bowl_df = data_loader.load_bowler_decision_matrix()
    elig_df = data_loader.load_eligibility_sensitivity()
    p_dist = data_loader.load_pressure_distribution()

    # Performance Uncertainty
    f1 = charts.build_performance_uncertainty_chart(bat_df, "batting", highlight_pid=1699)
    assert isinstance(f1, go.Figure)

    f2 = charts.build_performance_uncertainty_chart(bowl_df, "bowling", highlight_pid=2933)
    assert isinstance(f2, go.Figure)

    # Population Distribution
    f3 = charts.build_population_distribution_chart(bat_df, "batting", highlight_val=0.121, player_name="Suryakumar Yadav")
    assert isinstance(f3, go.Figure)

    # Metric A vs Metric B
    f4 = charts.build_metric_a_vs_metric_b_chart(bat_df, "batting")
    assert isinstance(f4, go.Figure)

    # Rank Comparison
    f5 = charts.build_rank_comparison_chart(bat_df, "batting")
    assert isinstance(f5, go.Figure)

    # Sample Size vs Uncertainty
    f6 = charts.build_sample_size_vs_uncertainty_chart(bat_df, bowl_df)
    assert isinstance(f6, go.Figure)

    # Eligibility Survival
    f7 = charts.build_eligibility_survival_chart(elig_df)
    assert isinstance(f7, go.Figure)

    # Pressure Phase Bar Chart
    f8 = charts.build_pressure_phase_bar_chart(p_dist)
    assert isinstance(f8, go.Figure)


# -----------------------------------------------------------------------------
# 4. Zero Data Fabrication Tests
# -----------------------------------------------------------------------------

def test_top_players_match_authoritative_values():
    """Verify that top players match verified values from Phase 5 / 5.1."""
    bat_df = data_loader.load_batter_decision_matrix()
    bowl_df = data_loader.load_bowler_decision_matrix()

    top_bat = bat_df.sort_values("primary_rank").iloc[0]
    assert top_bat["player_name"] == "Tim David"
    assert top_bat["player_id"] == 6396
    assert abs(top_bat["bayesian_posterior_mean"] - 0.1594) < 1e-4

    top_bowl = bowl_df.sort_values("primary_rank").iloc[0]
    assert top_bowl["player_name"] == "Jasprit Bumrah"
    assert top_bowl["player_id"] == 2933
    assert abs(top_bowl["bayesian_posterior_mean"] - 0.1040) < 1e-4
