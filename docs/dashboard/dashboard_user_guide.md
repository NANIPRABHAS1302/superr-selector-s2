# SupeRR Selector Season 2 — War Room Dashboard User Guide

## Overview

The **SupeRR Selector Cricket Analytics War Room Dashboard** is an interactive, research-grade sports analytics application designed for Rajasthan Royals analysts, scouts, coaches, and auction war room decision-makers.

It translates the multi-stage statistical pipeline (193,988 official IPL and T20I deliveries from 2022–2026) into actionable player intelligence, isolating execution quality under pressure while accounting for sample size and statistical uncertainty through Empirical Bayes shrinkage.

---

## 1. How to Launch the Application

Ensure the Python 3.12 virtual environment is activated:

```powershell
# From the project root:
.\.venv312\Scripts\python.exe -m streamlit run app/warroom_dashboard.py
```

Or if the virtual environment is already activated in PowerShell:

```powershell
streamlit run app/warroom_dashboard.py
```

The application will launch on `http://localhost:8501`.

---

## 2. Navigating the 7 Dashboard Pages

### Page 1: 📊 Executive Overview
**Purpose**: High-level macro perspective on dataset scope, population coverage, and talent distributions.
- **Top KPI Cards**:
  - **193,988 Official Deliveries**: Standard-innings balls from 2022 to 2026.
  - **824 Total Batters**: With **202 Qualified (24.5%)** under Spec 2.
  - **596 Total Bowlers**: With **184 Qualified (30.9%)** under Spec 2.
  - **Scope Exclusions**: Exactly 0 developmental fixtures and 0 Super Overs.
  - **Primary Qualification Standard**: Cumulative $\ge 60$ high-pressure deliveries faced/bowled ($\tau \ge 0.65$) across $\ge 5$ distinct matches.
- **Visualizations**:
  - Batting and Bowling talent distributions (Empirical Bayes posterior mean RAA/ball).
  - Roster decision tier breakdown tables.
  - Performance vs Uncertainty Funnel scatter plots.

---

### Page 2: 🏏 Batter Reliability Leaderboard
**Purpose**: Explore and filter all 824 batters evaluated by the Empirical Bayes shrinkage engine.
- **Primary Metric**: **Empirical Bayes Posterior Mean ($\hat{\theta}_i$)** in Runs Above Average per ball.
- **Features**:
  - **Search**: Instant case-insensitive name filter (e.g., "Suryakumar", "Klaasen", "David").
  - **Qualification Filter**: Toggle between "Qualified Only (Spec 2)", "Disqualified / Subthreshold Only", or "All Players".
  - **Format Exposure Filter**: Filter by "Both_IPL_and_T20I", "IPL_Only", or "T20I_Only".
  - **Decision Tier Multi-Select**: Filter by Tier 1 Elite, Tier 2 Specialist, Tier 3 Solid, Tier 4 Replacement, or Subthreshold.
  - **Dynamic Sorting**: Sort by Primary Rank, Conservative Lower Bound Rank, Metric A, Metric B, Strike Rate, Deliveries, or Matches.
  - **Export**: One-click download of filtered results to CSV (`batter_reliability_leaderboard_filtered.csv`).

---

### Page 3: 🎯 Bowler Reliability Leaderboard
**Purpose**: Multi-criteria evaluation of bowling run suppression and wicket taking under pressure.
- **Interpretation Rule**:
  - Positive RAA (+Metric A, +$\hat{\theta}_i$) denotes **above-average performance** (suppressing runs below venue-par expectation and taking wickets above baseline expectation).
  - High positive values indicate elite economy and wicket-taking under pressure.
- **Features**:
  - Search by bowler name (e.g. "Bumrah", "Narine", "Rashid", "Kuldeep").
  - Sort by Primary Rank, Conservative Rank, Metric A, Metric B, Economy Rate, Wickets Credited, or High-Pressure Balls.
  - Full statistical uncertainty display: Posterior Standard Error and 95% Credible Interval $[\text{CI}_{\text{lower}}, \text{CI}_{\text{upper}}]$.
  - One-click CSV export of filtered bowler cohorts.

---

### Page 4: 👤 Player Intelligence Profile
**Purpose**: In-depth analytical dossier for a single selected batter or bowler.
- **Selection**: Choose "Batter" or "Bowler", then search/select from the complete roster.
- **Profile Components**:
  - **Identity Header**: Name, Player ID, Role, Format Exposure badge, Roster Tier badge, and Qualification Status.
  - **Analytical KPI Grid**:
    - Primary Rank vs Conservative Lower-Bound Rank.
    - Reliability Index ($R_i$) and Shrinkage Factor ($B_i$).
    - Posterior Mean ($\hat{\theta}_i$) and Posterior Standard Error ($\text{SE}_i$).
    - Total Deliveries, Legal Balls, and High-Pressure Balls.
  - **Uncertainty Interval Visualization**: Horizontal error-bar chart comparing the player's 95% Credible Interval against raw observed mean ($Y_i$) and league baseline ($0.0$).
  - **Population Position**: Highlights where the player falls along the overall population distribution.
  - **Traditional vs Contextual Table**: Direct side-by-side comparison of standard statistics (Runs, Strike Rate / Economy, Wickets) against Contextual Metrics (Metric A, Metric B, Dismissal Cost / Wicket Credit).
  - **Format Exposure Matrix**: Full breakdown of matches, deliveries, and high-pressure balls between IPL and Men's T20I.
  - **Innings Phase Breakdown**: Direct delivery-level ball-by-ball aggregation across Powerplay (overs 1–6), Middle (overs 7–16), and Death (overs 17–20), explicitly distinguishing unavailable metrics (0 exposure) from numerical zero values.

---

### Page 5: ⏱️ Pressure & Leverage Analysis
**Purpose**: Examine continuous match-state pressure dynamics across T20 phases.
- **Continuous Sigmoid Architecture**:
  - Explains how continuous pressure $P_t \in [0.10, 1.00]$ weights every ball continuously ($\text{PW\_RAA}_t = P_t \times \text{RAA}_t$), avoiding arbitrary binary cutoffs.
- **Match Phase Elevators**:
  - Powerplay (overs 1–6): Mean Batting Pressure 0.4334, Bowling 0.4483.
  - Middle Phase (overs 7–16): Mean Batting Pressure 0.4944, Bowling 0.5307.
  - Death Overs (overs 17–20): Mean Batting Pressure 0.6187 (+23.1%), Bowling 0.5739.
- **Metric A vs Metric B Diagnostics**:
  - Interactive scatter plot illustrating the relationship between opportunity-dependent volume (Metric A) and opportunity-independent efficiency rate (Metric B).
- **Scientific Clarification**:
  - Clearly explains the difference between predicted-probability calibration bins and match leverage phases.

---

### Page 6: 🔬 Statistical Reliability Lab
**Purpose**: Interactive demonstration of Bayesian shrinkage principles and sensitivity analyses.
- **Eligibility Sensitivity Benchmark**:
  - Evaluates all 5 candidate specifications across 824 batters and 596 bowlers:
    - **Spec 1 (Lenient)**: $\ge 30$ HP balls & $\ge 5$ matches (309 batters, 256 bowlers).
    - **Spec 2 (Moderate Primary — Authoritative Standard)**: $\ge 60$ HP balls & $\ge 5$ matches (202 batters, 184 bowlers).
    - **Spec 3 (Strict)**: $\ge 100$ HP balls & $\ge 8$ matches (124 batters, 120 bowlers).
    - **Spec 4 (Very Lenient)**: $\ge 20$ HP balls & $\ge 3$ matches (377 batters, 306 bowlers).
    - **Spec 5 (Elite Volume)**: $\ge 150$ HP balls & $\ge 10$ matches (75 batters, 75 bowlers).
  - All thresholds evaluate cumulative high-pressure balls ($\tau \ge 0.65$) across distinct career matches.
  - Interactive player retention survival curve and sorting toggles (Natural Spec 1→5 vs Threshold Progression 20→150).
  - Expandable Phase 6.1 eligibility reconciliation audit table confirming zero discrepancy.
- **Shrinkage Law ($1/\sqrt{n}$ Decay)**:
  - Visualizes how posterior standard error decreases from $\sim 0.050$ down to $\le 0.022$ as ball sample size expands.
- **Primary vs Lower-Bound Ranking Sensitivity**:
  - Scatter plot comparing Primary Rank against Conservative Rank along the $y=x$ equality line.
  - Highlights high-variance specialist outliers who receive a variance discount under risk-averse selection.
- **Theoretical Core Principle**:
  - Explains why the Reliability Index $R_i$ is a precision diagnostic and must **never be added as a performance bonus** on top of the posterior mean.

---

### Page 7: 📜 Research Methodology & Audit
**Purpose**: Transparent documentation of the full 11-stage research journey and Phase 5.1 audit findings.
- **Official Phase 5.1 Scientific Limitations**:
  - Conditional Empirical Bayes intervals treat hyperparameters as fixed.
  - Eligibility criteria affect leaderboard coverage.
  - Expected models achieve modest incremental skill (+1.74% to +1.87% $R^2$) over format-by-phase baselines.
  - Rankings are model-dependent and complement qualitative scouting.
- **11-Stage Research Architecture**: Expandable technical walkthrough of every phase from dataset auditing to final verification.
- **Strictly Out-of-Fold Baselines Tables**:
  - **Expected Runs Models (Ridge)**: MAE, RMSE, $R^2$, and skill score improvements over Global Mean, Format Mean, Phase Mean, and Format $\times$ Phase Mean.
  - **Wicket Risk Models (Logistic)**: Rigorously distinguishes **Observed Event Prevalence** (5.26% batting / 5.10% bowling) from **Global Base-Rate Baseline Brier Score** (0.04988 / 0.04843) and **Out-of-Fold Model Brier Score** (0.04954 / 0.04816).
  - **Metric Reconciliation Audit Table**: Expandable Phase 6.1 audit view cross-referencing all statistical dimensions.

---

## 3. Decision Tiers & Roster Management Strategy

| Decision Tier | Qualification Criteria | Strategic Action in War Room |
| :--- | :--- | :--- |
| **Tier 1: Elite Reliable** | Qualified, Primary Rank $\le$ Top 10%, $R_i \ge 0.50$ | Core marquee retention / high-bid target. Proven reliability under maximum leverage. |
| **Tier 2: High-Impact Specialist** | Qualified, Primary Rank $\le$ Top 30%, $\hat{\theta}_i > +0.02$ | Tactical deployment (death overs, spin surge). High upside, moderate sample. |
| **Tier 3: Solid Contributor** | Qualified, $\hat{\theta}_i > 0.00$ | Reliable squad depth. Positive expected contribution above league average. |
| **Tier 4: Replacement Level** | Qualified, $\hat{\theta}_i \le 0.00$ | Upgrade candidate / non-retained. Net negative performance under pressure. |
| **Subthreshold (Developing / Low Sample)** | Disqualified ($<60$ HP balls or $<5$ matches) | Scouting watchlist / developmental pipeline. Sample size inadequate for primary ranking. |

---

## 4. Frequently Asked Questions

**Q: Why does Andre Russell rank #5 on Primary Mean but #11 on Conservative Lower Bound?**  
*A: Andre Russell has an elite observed mean under pressure ($Y_i = +0.2215$), but a moderate sample size ($n=785$ balls, $R=0.41, \text{SE}=0.0405$). The Conservative Lower Bound ($\hat{\theta}_i - 1.95996 \cdot \text{SE}_i$) explicitly penalizes estimation variance, providing a risk-averse alternative ranking.*

**Q: Why are 60 high-pressure balls required? Can a bowler bowl that in a few matches?**  
*A: In T20 cricket, a bowler can bowl a maximum of 4 overs (24 balls) per match. The 60 HP delivery threshold is strictly **cumulative across a minimum of 5 distinct matches**, averaging $\sim 12$ high-pressure deliveries per match.*

**Q: Why is the Reliability Index $R_i$ not added to the score?**  
*A: Because the posterior mean $\hat{\theta}_i = R_i Y_i + (1 - R_i)\mu_0$ already incorporates $R_i$ to the exact degree required by Bayes-optimal decision theory. Adding $R_i$ as an explicit bonus double-counts volume and unfairly penalizes efficient emerging players.*
