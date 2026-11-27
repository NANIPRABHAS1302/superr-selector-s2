# System Architecture & Technical Pipeline
## SupeRR Selector Season 2 — Pressure-Based Cricket Player Reliability Analytics

This document details the multi-stage computational architecture of the SupeRR Selector Season 2 analytics engine, from raw ball-by-ball inputs to interactive decision matrices and web applications.

---

## 1. System Pipeline Architecture (Mermaid Diagram)

```mermaid
flowchart TD
    subgraph DataIngestion ["1. Data Ingestion & Audit"]
        RAW["Raw Competition CSVs<br/>(237,170 rows across 6 tables)"] --> AUDIT["Phase 1: Dataset Audit<br/>(Schema, PK, Nullity & Anomaly Checks)"]
        AUDIT --> CLEAN["Phase 2: Canonical Cleaning<br/>(Standardize dismissals, balls & player IDs)"]
        CLEAN --> SCOPE["Official Scope Filtering<br/>(193,988 IPL & Men's T20I deliveries)"]
    end

    subgraph StateAndVenue ["2. Match State & Context Modeling"]
        SCOPE --> MATCHSTATE["Phase 3.1: Match-State Reconstruction<br/>(Balls remaining, wickets lost, required runs)"]
        SCOPE --> VENUE["Phase 3.2: Venue-Par Estimation<br/>(Hierarchical Bayes empirical shrinkage par)"]
    end

    subgraph PressureAndBaselines ["3. Pressure Engine & Expected Models"]
        MATCHSTATE --> PRESSURE["Phase 3.3: Continuous Pressure Engine<br/>(Wicket stress, rate stress, stage leverage -> PI in [0, 1])"]
        VENUE --> PRESSURE
        MATCHSTATE --> BASELINES["Phase 4.1: Expected Performance Models<br/>(Wicket-conditioned run and dismissal surfaces)"]
        VENUE --> BASELINES
    end

    subgraph ContextualAndBayes ["4. Value Attribution & Bayesian Reliability"]
        PRESSURE --> CONTEXT["Phase 4.2: Contextual Value Attribution<br/>(Scoring RAA, Dismissal Cost, Net Contextual RAA)"]
        BASELINES --> CONTEXT
        CONTEXT --> BAYES["Phase 4.3: Empirical Bayes Reliability<br/>(Normal-Normal hierarchical model, DerSimonian-Laird tau^2)"]
    end

    subgraph SelectionAndDelivery ["5. Decision Matrices & War Room App"]
        BAYES --> DECISION["Phase 5: Player Decision Matrices<br/>(Primary eligibility, 95% CIs, 2D Classification Grid)"]
        DECISION --> EXPORT["Authoritative Artifacts<br/>(batter_decision_matrix.csv, bowler_decision_matrix.csv)"]
        EXPORT --> DASHBOARD["Phase 6: War Room Dashboard<br/>(Streamlit + Plotly interactive analytics)"]
    end

    classDef stage fill:#1e293b,stroke:#38bdf8,stroke-width:2px,color:#f8fafc;
    class RAW,AUDIT,CLEAN,SCOPE,MATCHSTATE,VENUE,PRESSURE,BASELINES,CONTEXT,BAYES,DECISION,EXPORT,DASHBOARD stage;
```

---

## 2. Technical Stage-by-Stage Monograph

### Stage 1: Raw Ingestion & Schema Audit (`data_audit.py`)
- **Input**: 6 raw tables (`ball_by_ball.csv`, `matches.csv`, `competitions.csv`, `teams.csv`, `playing_eleven.csv`, `competition_team_player_mapping.csv`).
- **Function**: Validates primary key uniqueness, data types, cross-table foreign key integrity, and exact SHA-256 parity against raw archives.
- **Output**: Machine-readable schema inventory and quality diagnostics in `outputs/audit/`.

### Stage 2: Canonical Cleaning & Scope Filtering (`data_cleaning.py`)
- **Input**: Raw delivery logs (200,999 records).
- **Function**: Standardizes dismissal terminology, cleans extras accounting, resolves player identity collisions across tournaments, isolates 26 Super Over deliveries ($PI = 1.00$), and filters out 6,985 non-target developmental deliveries.
- **Output**: Authoritative 193,988-delivery primary analytical dataset (`official_ipl_t20i_deliveries.csv`).

### Stage 3: Match-State Reconstruction (`match_state.py`)
- **Input**: Cleaned deliveries and match metadata.
- **Function**: Chronologically reconstructs ball-by-ball game states: cumulative innings score, cumulative wickets lost, rolling 18-ball (3-over) recent wickets cluster, balls remaining in the 20-over allotment, and innings 2 chase state (runs required, revised targets under DLS).
- **Output**: Multi-feature match state table (`match_state_features.csv`).

### Stage 4: Venue-Par Estimation (`venue_par.py`)
- **Input**: Match-level aggregate scores partitioned across venues.
- **Function**: Evaluates raw venue run-rates and applies empirical Bayes shrinkage toward the global population mean ($8.24$ RPO) to prevent small-sample venue skewness.
- **Output**: Stabilized venue-par baselines for every tournament ground.

### Stage 5: Continuous Pressure Engine (`pressure_engine.py`)
- **Input**: Reconstructed match states and venue-par baselines.
- **Function**: Computes a continuous, bounded Pressure Index ($PI \in [0, 1]$) combining:
  1. *Wicket Stress*: Non-linear function of wickets lost relative to expectation and rolling collapse risk.
  2. *Scoring Rate Stress*: Venue-par deficit in Innings 1; Required Run Rate ratio ($RRR / \text{Par}$) in Innings 2.
  3. *Stage Leverage*: High-leverage death-over progression and crunch-time run chase multipliers.
- **Cutoff**: Deliveries with $PI \ge 0.65$ define the top-quartile High-Pressure (HP) regime.

### Stage 6: Expected Performance Models (`expected_performance.py`)
- **Input**: Delivery state coordinates (over, ball, wickets down, venue par).
- **Function**: Fits regularized baseline surfaces predicting expected runs ($\hat{r}$) and expected dismissal probability ($\hat{p}_{\text{wkt}}$) under neutral conditions using 5-fold out-of-fold cross-validation.
- **Output**: Unbiased neutral expectations for every delivery.

### Stage 7: Contextual Value Attribution (`contextual_value.py`)
- **Input**: Actual delivery outcomes versus expected baselines.
- **Function**: Calculates Runs Above Average (RAA) decomposed into:
  - *Scoring RAA*: Actual runs minus expected runs: $(r - \hat{r})$.
  - *Dismissal Cost*: Contextual run penalty for batter dismissals or bowling wicket credit: $-(p_{\text{wkt}} - \hat{p}_{\text{wkt}}) \times V_{\text{wkt}}$.
  - *Net Contextual Value*: Sum of scoring contribution and wicket equity.
- **Output**: Delivery-level contextual attribution tables.

### Stage 8: Empirical Bayes Reliability Framework (`bayesian_reliability.py`)
- **Input**: Player distributions of delivery-level contextual contributions.
- **Function**: Estimates a Normal-Normal hierarchical random-effects model:
  - Between-player variance ($\tau^2$) estimated via DerSimonian-Laird estimator ($\tau^2_{\text{bat}} = 0.002760$, $\tau^2_{\text{bowl}} = 0.002764$).
  - Individual sampling variance ($\text{SE}_i^2 = \tilde{s}_i^2 / n_i$) smoothed toward pooled variance $\sigma_0^2$.
  - Partial pooling shrinkage factor: $B_i = \text{SE}_i^2 / (\tau^2 + \text{SE}_i^2)$.
  - Reliability index: $R_i = 1 - B_i = \tau^2 / (\tau^2 + \text{SE}_i^2)$.
  - Posterior mean ($\hat{\theta}_i$) and 95% Credible Intervals ($\hat{\theta}_i \pm 1.96 \, \text{SE}_{\text{post}, i}$).

### Stage 9: Player Decision Matrices (`player_selection.py`)
- **Input**: Posterior distributions across all 824 batters and 596 bowlers.
- **Function**: Evaluates primary eligibility Spec 2 (60 HP balls, 5 matches), constructs the conservative lower bound ($L_i = \hat{\theta}_i - 1.96 \, \text{SE}_{\text{post}, i}$), and assigns players to a 2D Performance $\times$ Reliability classification grid:
  - Tier A (Elite) vs Tier B (High-Impact)
  - Category I (Robust) vs Category II (Moderate) vs Category III (Provisional)
- **Output**: Production decision matrices (`batter_decision_matrix.csv`, `bowler_decision_matrix.csv`).

### Stage 10: Interactive War Room Dashboard (`app/warroom_dashboard.py`)
- **Input**: Production decision matrices, reliability tables, and sensitivity profiles.
- **Function**: Professional Streamlit web application providing 7 analytical views:
  1. Executive Overview
  2. Batter Reliability Leaderboard
  3. Bowler Reliability Leaderboard
  4. Player Intelligence Profile
  5. Pressure & Leverage Analysis
  6. Statistical Reliability Lab
  7. Research Methodology & Audit Monograph
- **Design**: Built on pure data-driven components with zero hardcoded metrics and sub-second cached queries.
