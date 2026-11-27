"""SupeRR Selector Season 2 — Cricket Analytics War Room Dashboard.

Authoritative interactive sports analytics application evaluating player reliability,
pressure handling, Bayesian shrinkage, and statistical uncertainty in IPL & Men's T20I cricket.

Usage:
    streamlit run app/warroom_dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.components.pages import (
    page_batter_leaderboard,
    page_bowler_leaderboard,
    page_executive_overview,
    page_methodology,
    page_player_profile,
    page_pressure_analysis,
    page_reliability_lab,
)
from app.components.ui_elements import apply_custom_css

# Page Configuration
st.set_page_config(
    page_title="SupeRR Selector — Cricket Analytics War Room",
    page_icon="👑",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    """Main dashboard entrypoint and page router."""
    apply_custom_css()

    # Sidebar Navigation & Branding
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 10px 0 20px 0; border-bottom: 1px solid #1e293b; margin-bottom: 20px;">
                <h2 style="color: #f8fafc; font-size: 20px; font-weight: 700; margin: 0;">👑 SupeRR Selector</h2>
                <p style="color: #38bdf8; font-size: 12px; font-weight: 600; text-transform: uppercase; margin: 2px 0 0 0; letter-spacing: 0.5px;">Cricket Analytics War Room</p>
                <p style="color: #64748b; font-size: 11px; margin: 4px 0 0 0;">IPL & Men's T20I (2022–2026)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav_options = [
            "📊 Executive Overview",
            "🏏 Batter Reliability Leaderboard",
            "🎯 Bowler Reliability Leaderboard",
            "👤 Player Intelligence Profile",
            "⏱️ Pressure & Leverage Analysis",
            "🔬 Statistical Reliability Lab",
            "📜 Research Methodology & Audit",
        ]

        selected_page = st.radio("Navigation", nav_options, index=0)

        st.markdown("---")

        # Sidebar Metadata Cards
        st.markdown(
            """
            <div style="background: #131d31; border: 1px solid #1e293b; border-radius: 8px; padding: 12px; margin-bottom: 12px;">
                <div style="color: #94a3b8; font-size: 11px; font-weight: 600; text-transform: uppercase;">Verified Dataset Scope</div>
                <div style="color: #f8fafc; font-size: 15px; font-weight: 700; margin-top: 2px;">193,988 Deliveries</div>
                <div style="color: #64748b; font-size: 11px;">883 Official Matches (No Dev / SO)</div>
            </div>
            <div style="background: #131d31; border: 1px solid #1e293b; border-radius: 8px; padding: 12px; margin-bottom: 12px;">
                <div style="color: #94a3b8; font-size: 11px; font-weight: 600; text-transform: uppercase;">Primary Qualification</div>
                <div style="color: #34d399; font-size: 14px; font-weight: 700; margin-top: 2px;">Spec 2 Standard</div>
                <div style="color: #64748b; font-size: 11px;">≥60 HP Balls (tau ≥ 0.65) & ≥5 Matches</div>
            </div>
            <div style="background: #131d31; border: 1px solid #1e293b; border-radius: 8px; padding: 12px;">
                <div style="color: #94a3b8; font-size: 11px; font-weight: 600; text-transform: uppercase;">Scientific Audit Status</div>
                <div style="color: #fbbf24; font-size: 13px; font-weight: 700; margin-top: 2px;">Ready with Limitations</div>
                <div style="color: #64748b; font-size: 11px;">Phase 5.1 Verified (100 Tests Passed)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Page Routing
    if selected_page == "📊 Executive Overview":
        page_executive_overview.render_page()
    elif selected_page == "🏏 Batter Reliability Leaderboard":
        page_batter_leaderboard.render_page()
    elif selected_page == "🎯 Bowler Reliability Leaderboard":
        page_bowler_leaderboard.render_page()
    elif selected_page == "👤 Player Intelligence Profile":
        page_player_profile.render_page()
    elif selected_page == "⏱️ Pressure & Leverage Analysis":
        page_pressure_analysis.render_page()
    elif selected_page == "🔬 Statistical Reliability Lab":
        page_reliability_lab.render_page()
    elif selected_page == "📜 Research Methodology & Audit":
        page_methodology.render_page()


if __name__ == "__main__":
    main()
