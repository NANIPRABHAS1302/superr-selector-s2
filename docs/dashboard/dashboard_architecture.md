# SupeRR Selector Season 2 — Dashboard Architecture & Technical Specifications

## Architectural Overview

The **SupeRR Selector War Room Dashboard** is built as a modular, responsive, dark-themed sports analytics application using **Python 3.12**, **Streamlit**, **Plotly**, **Pandas**, and **NumPy**.

It strictly consumes precomputed, validated machine outputs from Phases 1–5.1 without performing expensive model re-training at runtime. This guarantees deterministic reproducibility, rapid page loads (<1 second), and read-only data integrity.

---

## 1. System Directory Structure

```text
app/
├── warroom_dashboard.py              # Main Streamlit application entrypoint & sidebar router
└── components/
    ├── __init__.py                   # Package initialization
    ├── data_loader.py                # Streamlit-cached loaders for Phase 5 & 5.1 artifacts
    ├── ui_elements.py                # Dark-themed CSS, KPI cards, badges, callouts
    ├── charts.py                     # Reusable Plotly chart builders with dark layout styling
    └── pages/
        ├── __init__.py               # Pages package
        ├── page_executive_overview.py # Page 1: Macro scope, distributions, roster tiers
        ├── page_batter_leaderboard.py # Page 2: Searchable batter decision matrix & export
        ├── page_bowler_leaderboard.py # Page 3: Searchable bowler decision matrix & export
        ├── page_player_profile.py     # Page 4: Single-player dossier, CI bars, format splits
        ├── page_pressure_analysis.py  # Page 5: Phase elevators, Metric A vs B scatter
        ├── page_reliability_lab.py    # Page 6: Shrinkage decay, sensitivity, non-redundancy
        └── page_methodology.py        # Page 7: 11-stage research walkthrough & limitations
```

---

## 2. End-to-End Data Flow Architecture

```mermaid
flowchart TD
    subgraph DataLayer ["Authoritative Artifacts Layer"]
        A1["batter_decision_matrix.csv\n(824 rows, 202 qualified)"]
        A2["bowler_decision_matrix.csv\n(596 rows, 184 qualified)"]
        A3["eligibility_sensitivity.csv\n(10 specifications)"]
        A4["ranking_sensitivity.csv\n(6 pairwise models)"]
        A5["format_comparison.csv\n(Dual vs IPL vs T20I)"]
        A6["phase5_1_audit_summary.json\n(Verified limits)"]
        A7["pressure_distribution.csv\n(Phases: Powerplay, Middle, Death)"]
    end

    subgraph CacheLayer ["Cached Data Loading Layer (app/components/data_loader.py)"]
        DL1["@st.cache_data\nload_batter_decision_matrix()"]
        DL2["@st.cache_data\nload_bowler_decision_matrix()"]
        DL3["@st.cache_data\nload_supplementary_metrics()"]
    end

    subgraph ComponentLayer ["Reusable Component Layer"]
        UI["ui_elements.py\n(Dark CSS, KPI Cards, Badges)"]
        CH["charts.py\n(Plotly Funnels, Distributions, CIs)"]
    end

    subgraph PageRouter ["Streamlit Page Router (app/warroom_dashboard.py)"]
        P1["Page 1: Executive Overview"]
        P2["Page 2: Batter Leaderboard"]
        P3["Page 3: Bowler Leaderboard"]
        P4["Page 4: Player Profile"]
        P5["Page 5: Pressure Analysis"]
        P6["Page 6: Reliability Lab"]
        P7["Page 7: Research Methodology"]
    end

    A1 --> DL1
    A2 --> DL2
    A3 & A4 & A5 & A6 & A7 --> DL3

    DL1 & DL2 & DL3 --> UI
    DL1 & DL2 & DL3 --> CH

    UI & CH --> P1
    UI & CH --> P2
    UI & CH --> P3
    UI & CH --> P4
    UI & CH --> P5
    UI & CH --> P6
    UI & CH --> P7
```

---

## 3. Component Interface Specifications

### 3.1 Data Loading Layer (`app/components/data_loader.py`)
- **Implements**:
  - `load_batter_decision_matrix() -> pd.DataFrame`
  - `load_bowler_decision_matrix() -> pd.DataFrame`
  - `load_eligibility_sensitivity() -> pd.DataFrame`
  - `load_ranking_sensitivity() -> pd.DataFrame`
  - `load_format_comparison() -> pd.DataFrame`
  - `load_selection_summary() -> dict`
  - `load_audit_summary() -> dict`
  - `load_pressure_distribution() -> pd.DataFrame`
  - `load_expected_baseline_comparison() -> pd.DataFrame`
  - `load_batter_phase_breakdown() -> pd.DataFrame`
  - `load_bowler_phase_breakdown() -> pd.DataFrame`
  - `load_dashboard_eligibility_reconciliation() -> pd.DataFrame`
  - `load_dashboard_metric_reconciliation() -> pd.DataFrame`
- **Caching Mechanism**:
  - Decorator `@st.cache_data(show_spinner=False)`.
  - In-memory caching prevents redundant file I/O on widget interactions or tab switches.
  - Path resolution uses `Path(__file__).resolve().parent.parent.parent` ensuring cross-platform stability.

### 3.2 UI Layer (`app/components/ui_elements.py`)
- **Theme**: Dark slate/navy (`#0b111e` base, `#131d31` card surfaces, `#1e293b` borders).
- **Accents**: Royal Cyan (`#38bdf8`) for batting; Emerald Teal (`#34d399`) for bowling; Amber (`#f59e0b`) for warnings and highlights.
- **Components**:
  - `render_header(title, subtitle)`: Hero header with gradient backdrop.
  - `render_kpi(title, value, subtitle, help_text)`: Standardized KPI card.
  - `render_callout(text, kind)`: Styled alert boxes (`info`, `warning`, `danger`, `success`).
  - `tier_badge_html(tier)`: HTML badges for decision tiers (`Tier 1: Elite`, `Tier 2: Specialist`, `Tier 3: Solid`, `Tier 4: Replace`, `Subthreshold`).

### 3.3 Charting Layer (`app/components/charts.py`)
- **Base Layout**: `_apply_dark_layout(fig, title, x_title, y_title)` sets transparent paper, slate plot background, grid lines, and crisp typography.
- **Chart Builders**:
  - `build_performance_uncertainty_chart(df, role, highlight_pid)`: Log-scale scatter with horizontal 95% Credible Interval error bars.
  - `build_population_distribution_chart(df, role, highlight_val, player_name)`: Histogram of posterior means with vertical marker.
  - `build_metric_a_vs_metric_b_chart(df, role)`: Scatter of per-delivery volume vs per-pressure efficiency rate.
  - `build_rank_comparison_chart(df, role)`: Primary rank vs conservative lower-bound rank along $y=x$.
  - `build_sample_size_vs_uncertainty_chart(bat_df, bowl_df)`: Shrinkage $1/\sqrt{n}$ decay curve across 824 batters and 596 bowlers.
  - `build_eligibility_survival_chart(elig_df)`: Survival curve across candidate specifications.
  - `build_pressure_phase_bar_chart(p_dist_df)`: Grouped bar chart comparing pressure in Powerplay, Middle, Death.

---

## 4. Performance & Robustness Safeguards

1. **Read-Only Data Guarantee**:
   - The application only opens and reads CSV and JSON artifacts. It never writes to `data/` or `outputs/`, completely eliminating data corruption risks.
2. **Safe Handling of Empty Filters**:
   - If a user enters a search query with no matching player or selects incompatible multi-tier filters, the UI renders gracefully with 0 rows without raising index errors.
3. **Disqualified Players Handling**:
   - In accordance with Phase 5 rules, disqualified players carry `NaN` ranks. The sorting functions explicitly specify `na_position="last"`, preventing disqualified players from usurping qualified ranks.
4. **Zero Model Recomputation**:
   - No Ridge or Logistic regression models are trained on page load. All predictions and posterior means are precomputed and cached.
