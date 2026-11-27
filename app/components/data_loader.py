"""Data loading module for SupeRR Selector War Room Dashboard.

Loads authoritative Phase 5 and Phase 5.1 analytical datasets with Streamlit caching.
Ensures zero data fabrication and read-only integrity.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)

# Base project directory resolution
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _resolve_path(rel_path: str) -> Path:
    """Resolve a relative path against the project root."""
    return PROJECT_ROOT / rel_path


@st.cache_data(show_spinner=False)
def load_batter_decision_matrix() -> pd.DataFrame:
    """Load authoritative batter decision matrix (824 batters, 202 qualified under Spec 2)."""
    p = _resolve_path("outputs/player_selection/batter_decision_matrix.csv")
    if not p.exists():
        st.error(f"Required artifact not found: {p}")
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_bowler_decision_matrix() -> pd.DataFrame:
    """Load authoritative bowler decision matrix (596 bowlers, 184 qualified under Spec 2)."""
    p = _resolve_path("outputs/player_selection/bowler_decision_matrix.csv")
    if not p.exists():
        st.error(f"Required artifact not found: {p}")
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_batter_player_metrics() -> pd.DataFrame:
    """Load complete analytical features for batters."""
    p = _resolve_path("outputs/player_selection/batter_player_metrics.csv")
    if not p.exists():
        st.error(f"Required artifact not found: {p}")
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_bowler_player_metrics() -> pd.DataFrame:
    """Load complete analytical features for bowlers."""
    p = _resolve_path("outputs/player_selection/bowler_player_metrics.csv")
    if not p.exists():
        st.error(f"Required artifact not found: {p}")
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_eligibility_sensitivity() -> pd.DataFrame:
    """Load eligibility threshold sensitivity across candidate specifications."""
    p = _resolve_path("outputs/player_selection/eligibility_sensitivity.csv")
    if not p.exists():
        st.error(f"Required artifact not found: {p}")
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_ranking_sensitivity() -> pd.DataFrame:
    """Load rank correlation and shift diagnostics across ranking models."""
    p = _resolve_path("outputs/player_selection/ranking_sensitivity.csv")
    if not p.exists():
        st.error(f"Required artifact not found: {p}")
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_format_comparison() -> pd.DataFrame:
    """Load format exposure breakdown (Dual-format vs IPL-only vs T20I-only)."""
    p = _resolve_path("outputs/player_selection/format_comparison.csv")
    if not p.exists():
        st.error(f"Required artifact not found: {p}")
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_selection_summary() -> Dict[str, Any]:
    """Load executive selection summary JSON."""
    p = _resolve_path("outputs/player_selection/selection_summary.json")
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_audit_summary() -> Dict[str, Any]:
    """Load Phase 5.1 scientific verification audit summary JSON."""
    p = _resolve_path("outputs/player_selection/phase5_1_audit_summary.json")
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_pressure_distribution() -> pd.DataFrame:
    """Load macro pressure distributions across match phases."""
    p = _resolve_path("outputs/pressure/pressure_distribution.csv")
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_pressure_validation() -> pd.DataFrame:
    """Load pressure threshold validation table."""
    p = _resolve_path("outputs/pressure/pressure_validation.csv")
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_expected_baseline_comparison() -> pd.DataFrame:
    """Load out-of-fold expected model baselines comparison."""
    p = _resolve_path("outputs/reliability/expected_model_baseline_oof_corrected.csv")
    if not p.exists():
        p_alt = _resolve_path("outputs/reliability/expected_model_baseline_comparison.csv")
        if p_alt.exists():
            return pd.read_csv(p_alt)
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_eligibility_reconciliation() -> pd.DataFrame:
    """Load step-by-step bowler eligibility reconciliation (Audit 2)."""
    p = _resolve_path("outputs/player_selection/eligibility_reconciliation.csv")
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_batter_phase_breakdown() -> pd.DataFrame:
    """Load authentic delivery-level batting metrics aggregated by match phase."""
    p = _resolve_path("outputs/player_selection/batter_phase_breakdown.csv")
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_bowler_phase_breakdown() -> pd.DataFrame:
    """Load authentic delivery-level bowling metrics aggregated by match phase."""
    p = _resolve_path("outputs/player_selection/bowler_phase_breakdown.csv")
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_dashboard_eligibility_reconciliation() -> pd.DataFrame:
    """Load Phase 6.1 eligibility specification audit reconciliation."""
    p = _resolve_path("outputs/player_selection/dashboard_eligibility_reconciliation.csv")
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_dashboard_metric_reconciliation() -> pd.DataFrame:
    """Load Phase 6.1 metric definition and Brier score audit reconciliation."""
    p = _resolve_path("outputs/player_selection/dashboard_metric_reconciliation.csv")
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_expected_validation_detailed() -> pd.DataFrame:
    """Load detailed out-of-fold validation slices for expected models."""
    p = _resolve_path("outputs/reliability/expected_model_validation_detailed.csv")
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)

