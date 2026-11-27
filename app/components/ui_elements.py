"""Reusable UI Elements and Styling for SupeRR Selector War Room Dashboard.

Provides:
- Modern dark-themed CSS styling (Slate/Navy with Royal Blue & Emerald accents).
- High-impact KPI cards.
- Custom decision tier and format badges.
- Technical metric explanation popovers/expanders.
"""

from __future__ import annotations

import streamlit as st


def apply_custom_css() -> None:
    """Inject custom CSS for modern sports analytics dark theme."""
    st.markdown(
        """
        <style>
        /* Base page background and typography */
        .stApp {
            background-color: #0b111e;
            color: #e2e8f0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }
        
        /* Main header container */
        .main-header {
            background: linear-gradient(135deg, #131d31 0%, #0d1527 100%);
            border: 1px solid #1e293b;
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 24px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.4);
        }
        .main-header h1 {
            color: #f8fafc;
            font-size: 28px;
            font-weight: 700;
            margin: 0 0 6px 0;
            letter-spacing: -0.5px;
        }
        .main-header p {
            color: #94a3b8;
            font-size: 14px;
            margin: 0;
        }
        
        /* KPI Cards */
        .kpi-card {
            background: #131d31;
            border: 1px solid #1e293b;
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 16px;
            transition: all 0.2s ease-in-out;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
        }
        .kpi-card:hover {
            border-color: #38bdf8;
            transform: translateY(-2px);
        }
        .kpi-title {
            color: #94a3b8;
            font-size: 12px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 6px;
        }
        .kpi-value {
            color: #f8fafc;
            font-size: 26px;
            font-weight: 700;
            letter-spacing: -0.5px;
            line-height: 1.1;
        }
        .kpi-subtitle {
            color: #64748b;
            font-size: 12px;
            margin-top: 6px;
        }
        
        /* Decision Tier Badges */
        .badge {
            display: inline-block;
            padding: 3px 8px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.3px;
        }
        .badge-tier1 {
            background-color: rgba(56, 189, 248, 0.15);
            color: #38bdf8;
            border: 1px solid rgba(56, 189, 248, 0.4);
        }
        .badge-tier2 {
            background-color: rgba(52, 211, 153, 0.15);
            color: #34d399;
            border: 1px solid rgba(52, 211, 153, 0.4);
        }
        .badge-tier3 {
            background-color: rgba(251, 191, 36, 0.15);
            color: #fbbf24;
            border: 1px solid rgba(251, 191, 36, 0.4);
        }
        .badge-tier4 {
            background-color: rgba(248, 113, 113, 0.15);
            color: #f87171;
            border: 1px solid rgba(248, 113, 113, 0.4);
        }
        .badge-sub {
            background-color: rgba(148, 163, 184, 0.15);
            color: #94a3b8;
            border: 1px solid rgba(148, 163, 184, 0.4);
        }
        
        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background-color: #0d1527;
            border-right: 1px solid #1e293b;
        }
        
        /* Dataframe styling */
        [data-testid="stDataFrame"] {
            border: 1px solid #1e293b;
            border-radius: 8px;
            background-color: #131d31;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(title: str, subtitle: str) -> None:
    """Render the standard application header."""
    st.markdown(
        f"""
        <div class="main-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(title: str, value: str | int | float, subtitle: str = "", help_text: str = "") -> None:
    """Render a compact KPI card."""
    help_html = f'<span title="{help_text}" style="cursor:help;">ℹ️</span>' if help_text else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-title">{title} {help_html}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_callout(text: str, kind: str = "info") -> None:
    """Render an informational or warning callout card."""
    kind_colors = {
        "info": ("#0284c7", "rgba(2, 132, 199, 0.1)"),
        "success": ("#10b981", "rgba(16, 185, 129, 0.1)"),
        "warning": ("#f59e0b", "rgba(245, 158, 11, 0.1)"),
        "danger": ("#ef4444", "rgba(239, 68, 68, 0.1)"),
    }
    border, bg = kind_colors.get(kind, kind_colors["info"])
    st.markdown(
        f"""
        <div style="background-color: {bg}; border-left: 4px solid {border}; padding: 12px 16px; border-radius: 6px; margin: 12px 0;">
            <span style="font-size: 13px; color: #f1f5f9;">{text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def tier_badge_html(tier: str) -> str:
    """Return colored HTML badge for a given decision tier."""
    if "Tier_1" in tier:
        return f'<span class="badge badge-tier1">Tier 1: Elite</span>'
    elif "Tier_2" in tier:
        return f'<span class="badge badge-tier2">Tier 2: Specialist</span>'
    elif "Tier_3" in tier:
        return f'<span class="badge badge-tier3">Tier 3: Solid</span>'
    elif "Tier_4" in tier:
        return f'<span class="badge badge-tier4">Tier 4: Replace</span>'
    else:
        return f'<span class="badge badge-sub">Subthreshold</span>'
