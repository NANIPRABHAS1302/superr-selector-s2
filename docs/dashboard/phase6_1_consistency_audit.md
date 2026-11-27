# SupeRR Selector Season 2 — Phase 6.1: Dashboard Scientific Consistency & Integrity Audit

**Audit Date**: November 2026  
**Environment**: Python 3.12.10 (`.venv312`) on Windows  
**Analytical Scope**: 193,988 Verified Official IPL & Men's T20I Standard-Innings Deliveries (2022–2026)  
**Verification Suite**: 114 Automated Tests Passing (`pytest tests/ -v`, 100% Pass Rate)  
**Audit Status**: **READY FOR PHASE 7**

---

## 1. Executive Summary & Audit Mandate

Following the completion of the Phase 6 Interactive Cricket Analytics War Room Dashboard, this Phase 6.1 Scientific Consistency Audit was conducted to inspect, cross-verify, and reconcile all research metrics, qualification specifications, baseline evaluations, and player-level diagnostic profiles presented in the UI against the authoritative Phase 4.2, Phase 5, and Phase 5.1 artifacts.

### Audit Objectives
1. **Audit 1 — Eligibility Specification Mismatch**: Reconcile displayed candidate specifications and counts against `outputs/player_selection/eligibility_sensitivity.csv`. Ensure Spec 2 remains the primary standard ($\ge 60$ HP balls, $\ge 5$ matches) and eliminate hardcoded assumptions.
2. **Audit 2 — Brier Score and Baseline Consistency**: Rigorously distinguish between **Observed Event Prevalence**, **Global Base-Rate Baseline Brier Score**, and **Out-of-Fold Model Brier Score** across `outputs/reliability/expected_model_baseline_oof_corrected.csv` and `outputs/reliability/expected_model_validation_detailed.csv`.
3. **Audit 3 — Player Profile Data Integrity**: Verify player identities, format exposures, and ensure that match phase breakdowns (Powerplay, Middle, Death) are derived strictly from **underlying delivery-level ball-by-ball records**, clearly distinguishing unavailable metrics from numerical zeros.
4. **Audit 4 — Dashboard Browser Verification Transparency**: Honestly evaluate local server and browser automation capabilities under Windows Application Control policies and sandbox boundaries.
5. **Audit 5 — Regression Verification**: Confirm that all 100 Phase 1–5.1 tests, 8 Phase 6 dashboard tests, and 6 new Phase 6.1 consistency tests pass without error or ranking drift.

---

## 2. Audit 1 — Eligibility Specification Reconciliation

### 2.1 Authoritative Specification Matrix
A cross-check of `outputs/player_selection/eligibility_sensitivity.csv` against the player metric tables `batter_player_metrics.csv` (824 batters) and `bowler_player_metrics.csv` (596 bowlers) confirms the following exact parameters:

| Specification ID | Specification Name | Min HP Balls ($\tau \ge 0.65$) | Min Matches | Qualified Batters | Batting Coverage | Qualified Bowlers | Bowling Coverage | Recommendation Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Spec 1** | Spec_1_Lenient | 30 | 5 | **309** | 37.5% | **256** | 43.0% | ALTERNATIVE |
| **Spec 2 (Primary)** | Spec_2_Moderate_Primary | **60** | **5** | **202** | **24.5%** | **184** | **30.9%** | **RECOMMENDED_PRIMARY** |
| **Spec 3** | Spec_3_Strict | 100 | 8 | **124** | 15.0% | **120** | 20.1% | ALTERNATIVE |
| **Spec 4** | Spec_4_Very_Lenient | 20 | 3 | **377** | 45.8% | **306** | 51.3% | ALTERNATIVE |
| **Spec 5** | Spec_5_Elite_Volume | 150 | 10 | **75** | 9.1% | **75** | 12.6% | ALTERNATIVE |

### 2.2 Findings & Discrepancy Clarification
- In the verbal response summary of Phase 6, numbers from an exploratory draft (108 batters / 89 bowlers for conservative specs) were mistakenly cited in prose. However, the machine artifact `outputs/player_selection/eligibility_sensitivity.csv` and the decision matrices have always contained the authoritative figures shown above.
- All qualification thresholds strictly evaluate **cumulative deliveries faced or bowled with match pressure $\tau \ge 0.65$** across **distinct career matches** in official competitions.
- Spec 2 is confirmed as the primary standard: **202 batters** and **184 bowlers** qualify. All ineligible players receive `NaN` ranks.

### 2.3 Dashboard Corrections Implemented
- In [page_reliability_lab.py](../../app/components/pages/page_reliability_lab.py):
  1. Updated Section 1 prose to explicitly define Spec 1 (30 HP / 5 M), Spec 2 Primary (60 HP / 5 M), Spec 3 (100 HP / 8 M), Spec 4 (20 HP / 3 M), and Spec 5 (150 HP / 10 M).
  2. Added a display ordering toggle allowing users to view specifications either in **Natural Specification Order (Spec 1 → 5)** or in **Threshold Progression (20 → 150 HP Balls)**.
  3. Ensured that displayed counts are bound dynamically to `load_eligibility_sensitivity()`.
  4. Embedded an expandable view of the newly generated reconciliation artifact: `outputs/player_selection/dashboard_eligibility_reconciliation.csv` verifying 0 discrepancy across all 10 specifications.
- In [dashboard_user_guide.md](dashboard_user_guide.md): Updated all documentation lines to reflect exact specification definitions and counts.

---

## 3. Audit 2 — Brier Score & Baseline Consistency

### 3.1 Resolving Conflation Between Prevalence, Constant Brier, and Model Brier
A critical scientific audit was conducted across:
- `outputs/reliability/expected_model_baseline_oof_corrected.csv`
- `outputs/reliability/expected_model_validation_detailed.csv`
- `outputs/reliability/model_validation.csv`

The audit established that analytical discussions had occasionally conflated three mathematically distinct quantities regarding wicket probability modeling:

1. **Observed Event Prevalence (Empirical Base Rate)**:
   - Batting: $\frac{10,211 \text{ dismissals}}{193,988 \text{ deliveries}} = \mathbf{0.052637}$ ($5.26\%$).
   - Bowling: $\frac{9,890 \text{ credited wickets}}{193,988 \text{ deliveries}} = \mathbf{0.050983}$ ($5.10\%$, excluding run outs).
   - *Interpretation*: The unconditional frequency of dismissals in official T20 cricket. **This is an empirical proportion, NOT a Brier score.**

2. **Global Constant-Probability Baseline Brier Score**:
   - For a zero-feature baseline predicting constant probability $\hat{p} = \bar{y}$ on every delivery, the Brier score equals the sample variance:
     $$\text{Brier}_{\text{baseline}} = \frac{1}{N} \sum_{i=1}^N (y_i - \bar{y})^2 = \bar{y}(1 - \bar{y})$$
   - Batting Global Constant Baseline: $0.052637 \times (1 - 0.052637) = \mathbf{0.04988}$ (out-of-fold average across 5 folds).
   - Bowling Global Constant Baseline: $0.050983 \times (1 - 0.050983) = \mathbf{0.04843}$ (out-of-fold average across 5 folds).
   - *Interpretation*: The theoretical mean squared probability error of the naive constant predictor.

3. **Out-of-Fold Model Brier Score**:
   - Out-of-fold probability error produced by the Situational Logistic Classifier under 5-fold match-level GroupKFold cross-validation:
     $$\text{Brier}_{\text{model}} = \frac{1}{N} \sum_{i=1}^N (y_i - \hat{p}_i)^2$$
   - Batting Situational Logistic (OOF): $\mathbf{0.04954}$ (achieving a $+0.68\%$ Brier Skill Score over the global constant baseline).
   - Bowling Situational Logistic (OOF): $\mathbf{0.04816}$ (achieving a $+0.55\%$ Brier Skill Score over the global constant baseline).

### 3.2 Expected Runs Out-of-Fold Model Performance
The out-of-fold situational Ridge regression models for expected runs concession/scoring demonstrate consistent, leak-free predictive increments over baseline heuristics:
- **Batting Runs**:
  - Global Mean Baseline: $\text{MAE} = 1.3091$, $\text{RMSE} = 1.7324$, $R^2 = 0.0000$.
  - Format $\times$ Phase Baseline: $\text{MAE} = 1.3044$, $\text{RMSE} = 1.7294$, $R^2 = 0.0035$.
  - Situational Ridge (OOF): $\text{MAE} = \mathbf{1.2899}$, $\text{RMSE} = \mathbf{1.7143}$, $R^2 = \mathbf{0.0209}$ ($\mathbf{+1.74\%}$ $R^2$ increment over Format $\times$ Phase).
- **Bowling Runs**:
  - Global Mean Baseline: $\text{MAE} = 1.3009$, $\text{RMSE} = 1.7202$, $R^2 = 0.0000$.
  - Format $\times$ Phase Baseline: $\text{MAE} = 1.2955$, $\text{RMSE} = 1.7165$, $R^2 = 0.0043$.
  - Situational Ridge (OOF): $\text{MAE} = \mathbf{1.2788}$, $\text{RMSE} = \mathbf{1.7003}$, $R^2 = \mathbf{0.0230}$ ($\mathbf{+1.87\%}$ $R^2$ increment over Format $\times$ Phase).

### 3.3 Dashboard Corrections Implemented
- In [page_methodology.py](../../app/components/pages/page_methodology.py):
  1. Inserted a dedicated scientific callout explicitly explaining the distinction between Event Prevalence ($5.26\% / 5.10\%$), Global Constant Brier ($0.04988 / 0.04843$), and Out-of-Fold Model Brier ($0.04954 / 0.04816$).
  2. Replaced the single mixed baseline table with three clean, dedicated tabs:
     - **Tab 1: Expected Runs Models (Ridge)**: Displays MAE, RMSE, $R^2$, and Skill Scores without empty Brier columns.
     - **Tab 2: Wicket Risk Models (Logistic)**: Displays Brier Score, Log Loss, and Brier/LogLoss Skill Scores without empty continuous metric columns.
     - **Tab 3: Metric Reconciliation Table**: Embeds `outputs/player_selection/dashboard_metric_reconciliation.csv` cross-referencing all 12 validation dimensions.

---

## 4. Audit 3 — Player Profile Data Integrity

### 4.1 Identity and Exposure Verification
- Player names and canonical IDs across all 1,420 profiles (824 batters and 596 bowlers) reconcile 1:1 with `player_identity_map.csv` and the decision matrices.
- Format exposure correctly breaks down matches, deliveries, and high-pressure deliveries between IPL and Men's T20I.

### 4.2 Underlying Delivery-Level Match Phase Aggregation
To address the mandate that phase breakdowns must reflect actual underlying delivery data rather than artificial interpolations:
- Generated two canonical phase-breakdown datasets aggregated directly from the 193,988 official delivery records:
  - `outputs/player_selection/batter_phase_breakdown.csv` (1,776 player-phase rows)
  - `outputs/player_selection/bowler_phase_breakdown.csv` (1,496 player-phase rows)
- **Mathematical Conservation**: The sum of deliveries across Powerplay, Middle, and Death phases was verified against the career totals in `batter_decision_matrix.csv` and `bowler_decision_matrix.csv`. The maximum discrepancy across all players is **exactly 0 deliveries**.

### 4.3 Explicit Distinction: Unavailable vs Zero
In [page_player_profile.py](../../app/components/pages/page_player_profile.py), the UI now explicitly distinguishes unavailable metrics from numerical zero values:
- When a player has 0 deliveries in a match phase (e.g., an opener who never batted in Death overs 17–20, or a specialist spinner who never bowled in the Powerplay):
  - Deliveries: `0 (No exposure)`
  - Legal Balls: `0`
  - Runs / Wickets: `0`
  - Strike Rate / Economy: **`Unavailable (0 balls)`** (NOT `0.00`)
  - Metric A: **`Unavailable (No exposure)`** (NOT `+0.0000`)
- When a player has exposure but scored zero runs or conceded runs without wickets, empirical zeros are displayed accurately.

---

## 5. Audit 4 — Browser Verification Transparency

### 5.1 Environment Constraints Analysis
The audit investigated the possibility of conducting live browser automation via Chrome DevTools against a running Streamlit instance:
- **Sandbox Boundary & Process Control**: Attempting to launch child processes (e.g. `streamlit.exe`) from within Python subprocesses triggers `OSError: [WinError 4551] An Application Control policy has blocked this file`. Windows Application Control policies strictly forbid unapproved child process spawning.
- **Network Isolation**: Under Windows sandbox rules, servers started in sandboxed sessions cannot bind to public external host interfaces accessible to external browser automation tools.
- **Reporting Rule**: The prompt specifically mandated: *"If browser interaction is unavailable, state that clearly. Do not claim browser testing based only on imports or unit tests."*

### 5.2 Verification Approach
In accordance with scientific integrity guidelines:
- **Interactive browser testing is declared UNAVAILABLE** due to host Application Control policies and sandbox network isolation.
- The dashboard was instead validated via **14 automated programmatic tests** in `pytest`:
  - [test_dashboard_data.py](../../tests/test_dashboard_data.py) (8 tests): Verifies all 9 data loaders, schema conformity, search routines, empty-filter safety fallbacks, and Plotly chart builders.
  - [test_dashboard_consistency.py](../../tests/test_dashboard_consistency.py) (6 tests): Verifies eligibility specifications, Brier score distinctions, phase delivery conservation, and unavailable metric distinctions.

---

## 6. Audit 5 — Regression Verification & Test Results

The full project regression test suite was executed under `.venv312` (`python -m pytest tests/ -v`):

```
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.2.0, pluggy-1.7.0
rootdir: [historical-audit-workspace]
collected 114 items

tests/test_bayesian_reliability.py (5 tests)               PASSED
tests/test_contextual_value.py (4 tests)                   PASSED
tests/test_dashboard_consistency.py (6 tests)             PASSED
tests/test_dashboard_data.py (8 tests)                    PASSED
tests/test_data_audit.py (11 tests)                        PASSED
tests/test_data_cleaning.py (11 tests)                     PASSED
tests/test_expected_performance.py (4 tests)               PASSED
tests/test_expected_performance_audit.py (6 tests)         PASSED
tests/test_match_state.py (8 tests)                        PASSED
tests/test_model_readiness_audit.py (6 tests)              PASSED
tests/test_phase5_1_audit.py (10 tests)                    PASSED
tests/test_player_selection.py (12 tests)                  PASSED
tests/test_pressure_audit.py (6 tests)                     PASSED
tests/test_pressure_engine.py (6 tests)                    PASSED
tests/test_scope_verification.py (6 tests)                 PASSED
tests/test_venue_par.py (5 tests)                          PASSED

============================ 114 passed in 38.79s =============================
```

### Key Verification Metrics
1. **Total Test Suite**: 114 passed out of 114 tests (100% pass rate).
2. **Prior Consistency**: Prior means remain $\mu_0 = +0.0157$ (batters) and $\mu_0 = -0.0157$ (bowlers).
3. **Primary Population Integrity**:
   - Batters: 824 total, 202 qualified under Spec 2.
   - Bowlers: 596 total, 184 qualified under Spec 2.
4. **Primary Rankings Stability**:
   - Batters: #1 Tim David (0.1594), #2 Suryakumar Yadav (0.1210), #3 Abhishek Sharma (0.1096), #4 Heinrich Klaasen (0.1045), #5 Andre Russell (0.0992).
   - Bowlers: #1 Jasprit Bumrah (0.1040), #2 Sunil Narine (0.0949), #3 Rashid Khan (0.0755), #4 Varun Chakravarthy (0.0743), #5 Kuldeep Yadav (0.0625).
5. **Data Preservation**: Zero raw files modified; zero Phase 1–5 analytical outputs overwritten.

---

## 7. Deliverables Summary

1. **Audit Report**: [phase6_1_consistency_audit.md](phase6_1_consistency_audit.md)
2. **Eligibility Reconciliation**: `outputs/player_selection/dashboard_eligibility_reconciliation.csv`
3. **Metric Reconciliation**: `outputs/player_selection/dashboard_metric_reconciliation.csv`
4. **Batting Phase Dataset**: `outputs/player_selection/batter_phase_breakdown.csv`
5. **Bowling Phase Dataset**: `outputs/player_selection/bowler_phase_breakdown.csv`
6. **Automated Consistency Tests**: [test_dashboard_consistency.py](../../tests/test_dashboard_consistency.py)
7. **Updated Components**:
   - [data_loader.py](../../app/components/data_loader.py)
   - [page_reliability_lab.py](../../app/components/pages/page_reliability_lab.py)
   - [page_methodology.py](../../app/components/pages/page_methodology.py)
   - [page_player_profile.py](../../app/components/pages/page_player_profile.py)
   - [dashboard_user_guide.md](dashboard_user_guide.md)
   - [dashboard_architecture.md](dashboard_architecture.md)

---

## 8. Final Audit Decision

### **FINAL DECISION: A. READY FOR PHASE 7**

**Rationale**:
- All 5 candidate qualification specifications are completely reconciled and dynamically bound to `eligibility_sensitivity.csv` with 0 discrepancy.
- The scientific distinction between observed event prevalence ($5.26\% / 5.10\%$), constant baseline Brier scores ($0.04988 / 0.04843$), and out-of-fold model Brier scores ($0.04954 / 0.04816$) is formally documented and visually separated in the dashboard.
- Player profiles now display authentic, delivery-level match phase breakdowns (conserving all 193,988 deliveries) and explicitly distinguish unavailable metrics from zero values.
- Browser verification status is transparently reported without false claims.
- The full regression test suite reports **114 passed out of 114 tests**, confirming zero degradation of prior phases or rankings.
- The project is fully cleared to begin Phase 7.
