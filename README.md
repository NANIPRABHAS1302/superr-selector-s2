<div align="center">

# SupeRR Selector Season 2

### Pressure-Based Cricket Player Reliability & IPL 2027 Auction Valuation Analytics

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Modeling: Empirical Bayes](https://img.shields.io/badge/Modeling-Empirical%20Bayes%20%7C%20Shrinkage-6f42c1)](docs/methodology/bayesian_reliability_methodology.md)
[![Pytest](https://img.shields.io/badge/Pytest-115%2F115%20Passed-2ea44f)](tests/)
[![Dashboard: Streamlit War Room](https://img.shields.io/badge/Dashboard-Streamlit%20War%20Room-FF4B4B?logo=streamlit&logoColor=white)](app/warroom_dashboard.py)
[![Domain: IPL 2027 Auction Analytics](https://img.shields.io/badge/Domain-IPL%202027%20Auction%20Analytics-008080)](docs/ARCHITECTURE.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue)](pyproject.toml)

<p>
  <a href="#1-domain--business-problem">Problem</a> ·
  <a href="#2-system-architecture--workflow">Architecture</a> ·
  <a href="#5-key-outputs--deliverables">Results</a> ·
  <a href="#6-quick-start-download-install--run">Quick Start</a> ·
  <a href="#7-verification--audit-suite">Audit Suite</a> ·
  <a href="#8-author">Author</a>
</p>

</div>

---

## 1. Domain & Business Problem

In professional franchise sports—specifically the **IPL 2027 player auction**—scouting teams allocate tens of millions of dollars under a strict salary cap. Yet conventional evaluation relies heavily on unweighted season averages (batting strike rate, bowling economy rate). For a hiring manager or quantitative analyst outside cricket, that is equivalent to **ranking portfolio managers on raw return without adjusting for market volatility, benchmark difficulty, or length of track record**.

Evaluated across **193,988 official deliveries** (819 validated Indian Premier League & ICC Men's T20 International matches from **2022–2026**, filtered from 237,170 raw records across 883 matches), traditional box-score metrics fail in four costly ways:

1. **Context Blindness**: Scoring quickly in low-leverage "garbage time" is rewarded equally to rescuing a collapsing innings or defending a narrow target in the final over.
2. **Phase & Venue Conflation**: Flat batting stadiums inflate every player's raw numbers relative to bowlers and batters competing on slower pitches.
3. **Small-Sample Illusions**: A player with a hot 25-ball streak looks identical to a multi-season veteran when uncertainty is ignored—causing massive auction overpayments.
4. **Binary Cutoff Artifacts**: Naive "last 5 overs only" heuristics miss high-stakes middle-over collapses and early run-chase crises.

### How SupeRR Selector Solves It

1. **Continuous Pressure Index ($PI \in [0, 1]$)**: Quantifies situational stress on every delivery using wicket collapse risk, venue-adjusted scoring-rate deficit (or required run rate in chases), and stage leverage—isolating top-quartile **High-Pressure (HP)** deliveries ($PI \ge 0.65$).
2. **Out-of-Fold Expected Baselines & Contextual Value (RAA)**: Uses 5-fold cross-validated expected runs and dismissal surfaces conditioned on match state and shrunk venue pars to compute net **Runs Above Average (RAA)** on every ball.
3. **Hierarchical Empirical Bayes Shrinkage**: Applies a Normal-Normal random-effects model (DerSimonian-Laird $\tau^2_{\text{bat}} = 0.002760$, $\tau^2_{\text{bowl}} = 0.002764$) to compute each player's shrunk posterior ability ($\hat{\theta}_i$), statistical reliability index ($R_i \in [0, 1]$), and **conservative 95% lower bound** ($L_i = \hat{\theta}_i - 1.96\,\text{SE}_{\text{post}, i}$) for risk-adjusted auction tiering.

---

## 2. System Architecture & Workflow

The repository provides both a **9-stage modular research & dashboard package** ([`src/superr_selector/`](src/superr_selector/) + [`app/warroom_dashboard.py`](app/warroom_dashboard.py)) and a **streamlined end-to-end CLI pipeline** ([`run_all.py`](run_all.py) orchestrating `data_loader.py` → `pressure_engine.py` → `bayesian_scorer.py` → `visualizer.py`).

```mermaid
flowchart TD
    RAW["Raw Relational Tables<br/>(6 CSVs, 237,170 rows)"] --> INGEST["Data Ingestion & Scope Audit<br/>(src/data_loader.py | data_audit.py | data_cleaning.py)"]
    INGEST --> STATE["Match-State & Venue-Par Shrinkage<br/>(match_state.py | venue_par.py — 193,988 official deliveries)"]
    STATE --> PRESSURE["Continuous Pressure Engine<br/>(src/pressure_engine.py | superr_selector/pressure_engine.py — PI in [0, 1])"]
    STATE --> EXP["Expected Performance & Contextual RAA<br/>(expected_performance.py | contextual_value.py)"]
    PRESSURE --> BAYES["Empirical Bayes Scorer & Shrinkage<br/>(src/bayesian_scorer.py | bayesian_reliability.py)"]
    EXP --> BAYES
    BAYES --> SELECT["Player Selection & 2D Decision Tiers<br/>(player_selection.py — Spec 2: 202 Bat / 184 Bowl)"]
    SELECT --> REPORT["Visuals, Audit Scripts & War Room UI<br/>(src/visualizer.py | scripts/*.py | app/warroom_dashboard.py)"]
    REPORT --> OUT["IPL 2027 Auction Deliverables<br/>(outputs/ & docs/research/)"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete stage-by-stage mathematical monograph.

---

## 3. Tech Stack & Skills Matrix

| Domain | Technologies & Methods Implemented |
| :--- | :--- |
| **Core Language** | Python 3.12+ (validated on Python 3.12.10 & 3.14.4), `pathlib`, type annotations, `pyproject.toml` packaging |
| **Statistical & ML Modeling** | SciPy (`scipy.special.expit`), Scikit-Learn (5-fold out-of-fold expected runs & dismissal calibration), Normal-Normal Empirical Bayes shrinkage (DerSimonian-Laird $\tau^2$), 95% credible intervals & lower-bound ranking |
| **Data Engineering** | Pandas, NumPy, 6-table relational joins (237,170 raw rows → 193,988 official deliveries), SHA-256 data parity verification, DLS rain-revised target & Super Over state reconstruction |
| **Visualization & Reporting** | Matplotlib (300-DPI publication figures), Seaborn, Plotly, 7-page interactive Streamlit War Room Dashboard, automated Markdown & JSON audit artifacts |
| **Software Engineering & QA** | Pytest (115 tests across 16 suites, marker-based clean-clone testing), modular package design, independent numerical reconciliation & sensitivity scripts |

---

## 4. Repository Structure

```text
SupeRR-Selector-S2/
├── app/                                      # Interactive 7-page Streamlit War Room Dashboard
│   ├── warroom_dashboard.py                  # Main application entrypoint
│   └── components/                           # Cached data loader, Plotly charts, UI pages
├── src/                                      # Core analytics & streamlined CLI modules
│   ├── config.py                             # Thresholds, team weights, output paths
│   ├── data_loader.py                        # Relational join, match state & venue par
│   ├── pressure_engine.py                    # Continuous ball-by-ball Pressure Index
│   ├── bayesian_scorer.py                    # Empirical Bayes PRI scoring & CSV/synth export
│   ├── visualizer.py                         # 300-DPI matplotlib presentation charts
│   └── superr_selector/                      # Modular 9-stage production research package
│       ├── data_audit.py                     # Phase 1: Schema, PK & SHA-256 parity checks
│       ├── data_cleaning.py                  # Phase 2: Canonical cleaning & scope filtering
│       ├── match_state.py                    # Phase 3.1: Innings state & collapse tracking
│       ├── venue_par.py                      # Phase 3.2: Empirical Bayes ground par priors
│       ├── pressure_engine.py                # Phase 3.3: Continuous situational pressure
│       ├── expected_performance.py           # Phase 4.1: Out-of-fold expected surfaces
│       ├── contextual_value.py               # Phase 4.2: Runs Above Average (RAA) attribution
│       ├── bayesian_reliability.py           # Phase 4.3: Normal-Normal posterior & tau^2
│       └── player_selection.py               # Phase 5: Decision matrices & 2D auction tiers
├── scripts/                                  # 18 reproduction, sensitivity & forensic scripts
│   ├── audit_dataset.py                      # Raw data integrity & scope verification
│   ├── build_player_decision_matrix.py       # Rebuilds player selection CSVs & JSONs
│   ├── independent_ranking_reproduction.py   # End-to-end independent mathematical audit
│   ├── top10_sensitivity_and_deep_dive.py    # Top-10 threshold & cutoff sensitivity study
│   └── ...                                   # 14 additional audit & figure generation scripts
├── tests/                                    # 16 automated test suites (115 total tests)
├── docs/                                     # Architecture, installation, methodology & research
│   ├── ARCHITECTURE.md                       # Pipeline design & mathematical breakdown
│   ├── INSTALLATION.md                       # Detailed multi-OS environment guide
│   ├── RESEARCH_INDEX.md                     # Master index of research & Phase 7/8 audits
│   ├── dashboard/                            # Dashboard architecture, user guide & audits
│   ├── data_audit/                           # Data dictionary & quality report
│   ├── data_cleaning/                        # Cleaning methodology & scope verification
│   ├── methodology/                          # Phase 3–5 methodology & scientific audits
│   └── research/                             # Full research paper & forensic monographs
├── data/
│   └── README.md                             # Provenance & redistribution policy (raw CSVs gitignored)
├── outputs/                                  # Lightweight pre-computed deliverables (<1 MB/file)
│   ├── figures/                              # Publication pressure & quadrant visuals (PNG)
│   ├── player_selection/                     # Decision matrices, phase splits & uncertainty plots
│   ├── pressure/                             # Macro pressure distributions & venue pars
│   ├── reliability/                          # Posterior summaries & OOF baseline validations
│   ├── research/                             # Numerical reconciliation & audit JSON/CSVs
│   ├── tables/                               # Top-10 & qualified batter/bowler summary tables
│   └── synthetic_sample_data.csv             # Synthetic demo slice for standalone verification
├── notebooks/                                # Placeholder (.gitkeep) for exploratory notebooks
├── run_all.py                                # Streamlined CLI pipeline runner
├── requirements.txt                          # Pinned minimum dependency versions
├── pyproject.toml                            # Package metadata & pytest configuration
├── .gitignore                                # Excludes caches, .venv, raw/processed data (>50 MB)
└── README.md                                 # Project overview & quick-start guide
```

---

## 5. Key Outputs & Deliverables

Running the analytical pipeline produces full population rankings (**824 batters** and **596 bowlers**), sensitivity diagnostics, 300-DPI charts, and machine-readable reconciliation audits.

### Authoritative Top 10 Batters & Bowlers (Primary Spec 2: $\ge 60$ HP Balls, $\ge 5$ Matches)

<details open>
<summary><strong>Top 10 Batters Under Pressure (202 Qualified Batters)</strong></summary>

| Rank | Player Name | Post Mean ($\hat{\theta}$) | Post SE | 95% Credible Interval | Lower Bound ($L_i$) | HP Balls ($P \ge 0.65$) | Matches | Reliability ($R$) | Decision Tier |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **Tim David** | **+0.1594** | 0.0324 | [+0.0960, +0.2228] | +0.0960 | 467 | 98 | 0.6206 | Tier 1: Elite Reliable |
| **#2** | **Suryakumar Yadav** | **+0.1210** | 0.0217 | [+0.0784, +0.1637] | +0.0784 | 251 | 139 | 0.8286 | Tier 1: Elite Reliable |
| **#3** | **Abhishek Sharma** | **+0.1096** | 0.0241 | [+0.0624, +0.1567] | +0.0624 | 64 | 130 | 0.7903 | Tier 1: Elite Reliable |
| **#4** | **Heinrich Klaasen** | **+0.1045** | 0.0275 | [+0.0507, +0.1583] | +0.0507 | 292 | 72 | 0.7270 | Tier 1: Elite Reliable |
| **#5** | **Andre Russell** | **+0.0992** | 0.0405 | [+0.0198, +0.1786] | +0.0198 | 383 | 57 | 0.4057 | Tier 2: High-Impact Specialist |
| **#6** | **Rajat Patidar** | **+0.0976** | 0.0310 | [+0.0368, +0.1584] | +0.0368 | 76 | 48 | 0.6510 | Tier 1: Elite Reliable |
| **#7** | **Tilak Varma** | **+0.0896** | 0.0214 | [+0.0476, +0.1316] | +0.0476 | 488 | 123 | 0.8334 | Tier 1: Elite Reliable |
| **#8** | **Rinku Singh** | **+0.0873** | 0.0300 | [+0.0286, +0.1460] | +0.0286 | 469 | 83 | 0.6748 | Tier 1: Elite Reliable |
| **#9** | **Romario Shepherd** | **+0.0862** | 0.0410 | [+0.0058, +0.1666] | +0.0058 | 516 | 68 | 0.3906 | Tier 2: High-Impact Specialist |
| **#10** | **Dinesh Karthik** | **+0.0826** | 0.0382 | [+0.0076, +0.1575] | +0.0076 | 317 | 61 | 0.4703 | Tier 2: High-Impact Specialist |

</details>

<details open>
<summary><strong>Top 10 Bowlers Under Pressure (184 Qualified Bowlers)</strong></summary>

| Rank | Player Name | Post Mean ($\hat{\theta}$) | Post SE | 95% Credible Interval | Lower Bound ($L_i$) | HP Balls ($P \ge 0.65$) | Matches | Reliability ($R$) | Decision Tier |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **Jasprit Bumrah** | **+0.1040** | 0.0253 | [+0.0543, +0.1536] | +0.0543 | 372 | 76 | 0.7676 | Tier 1: Elite Reliable |
| **#2** | **Sunil Narine** | **+0.0949** | 0.0254 | [+0.0450, +0.1447] | +0.0450 | 298 | 66 | 0.7658 | Tier 1: Elite Reliable |
| **#3** | **Rashid Khan** | **+0.0755** | 0.0222 | [+0.0320, +0.1190] | +0.0320 | 605 | 119 | 0.8210 | Tier 1: Elite Reliable |
| **#4** | **Varun Chakravarthy** | **+0.0743** | 0.0264 | [+0.0225, +0.1261] | +0.0225 | 356 | 87 | 0.7474 | Tier 1: Elite Reliable |
| **#5** | **Kuldeep Yadav** | **+0.0625** | 0.0258 | [+0.0120, +0.1130] | +0.0120 | 405 | 85 | 0.7599 | Tier 1: Elite Reliable |
| **#6** | **Nathan Ellis** | **+0.0562** | 0.0322 | [-0.0069, +0.1194] | -0.0069 | 279 | 42 | 0.6256 | Tier 2: High-Impact Specialist |
| **#7** | **Matheesha Pathirana** | **+0.0559** | 0.0295 | [-0.0020, +0.1138] | -0.0020 | 358 | 54 | 0.6848 | Tier 2: High-Impact Specialist |
| **#8** | **Mohammad Nawaz** | **+0.0544** | 0.0340 | [-0.0123, +0.1211] | -0.0123 | 145 | 52 | 0.5810 | Tier 2: High-Impact Specialist |
| **#9** | **Bhuvneshwar Kumar** | **+0.0540** | 0.0251 | [+0.0048, +0.1032] | +0.0048 | 367 | 101 | 0.7726 | Tier 1: Elite Reliable |
| **#10** | **Wanindu Hasaranga** | **+0.0528** | 0.0278 | [-0.0016, +0.1072] | -0.0016 | 481 | 91 | 0.7212 | Tier 2: High-Impact Specialist |

</details>

> [!NOTE]
> These rankings are methodology-dependent analytical evaluations conditioned on continuous pressure modeling, out-of-fold expected baselines, and Empirical Bayes shrinkage. Full reconciliation tables are stored in `outputs/player_selection/`, `outputs/reliability/`, and `outputs/research/`, and detailed in [docs/research/research_paper.md](docs/research/research_paper.md).

### Preview Visuals

![Asymmetric Batting vs Bowling Pressure Surface](outputs/figures/pressure_vs_rrr.png)
*Figure: Asymmetric 2nd-innings Pressure Index heatmaps across Required Run Rate (RRR) and Wickets in Hand.*

![Batter Empirical Bayes Posterior Performance vs 95% Credible Intervals](outputs/player_selection/figures/batter_performance_uncertainty.png)
*Figure: Funnel convergence of Empirical Bayes posterior means ($\hat{\theta}_i$) and 95% credible intervals across all 824 batters.*

---

## 6. Quick Start (Download, Install & Run)

### 1. Clone the Repository
```bash
git clone https://github.com/NANIPRABHAS1302/superr-selector-s2.git
cd superr-selector-s2
```

### 2. Create a Virtual Environment & Install Dependencies

**Windows (PowerShell)**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Launch the Interactive War Room Dashboard (Works Out of the Box)
Pre-computed lightweight decision matrices in `outputs/` allow the 7-page Streamlit application to run immediately in a clean clone:
```bash
python -m streamlit run app/warroom_dashboard.py
```

### 4. Run the Full Pipeline & Audit Scripts (Requires Authorized Raw Data)
Proprietary ball-by-ball competition CSVs (`Data Pack/` / `data/raw/*.csv`) are excluded via `.gitignore` (see [data/README.md](data/README.md)). Once placed locally, you can re-generate all artifacts end-to-end:
```bash
# Streamlined CLI pipeline (outputs/tables/, outputs/figures/, outputs/SupeRR_Selector_S2_Methodology_Report.md)
python run_all.py

# Or run modular research & audit scripts individually:
python scripts/audit_dataset.py
python scripts/build_player_decision_matrix.py
python scripts/independent_ranking_reproduction.py
```

See [docs/INSTALLATION.md](docs/INSTALLATION.md) for troubleshooting and platform notes.

---

## 7. Verification & Audit Suite

Quality assurance is enforced via a **115-test Pytest suite** spanning 16 modules in [`tests/`](tests/), configured in [`pyproject.toml`](pyproject.toml).

```bash
# Public clean-clone suite (runs all 54 self-contained mathematical & dashboard checks)
pytest -m "not requires_raw_data and not requires_processed_data" -v

# Full pipeline suite (115 passed when raw & processed data are present locally)
pytest -v
```

| Audit Domain | Test Modules | What It Verifies |
| :--- | :--- | :--- |
| **Data Audit & Cleaning** | `test_data_audit.py`, `test_data_cleaning.py`, `test_scope_verification.py` | Raw schema & SHA-256 parity, dismissal mapping, DLS & Super Over isolation, 193,988-delivery scope conservation |
| **Match State & Venue Par** | `test_match_state.py`, `test_venue_par.py` | Chronological balls/wickets tracking, shortened-over scaling, empirical Bayes venue shrinkage & leave-one-out leakage guards |
| **Continuous Pressure Engine** | `test_pressure_engine.py`, `test_pressure_audit.py` | Bounded $PI \in [0, 1]$ behavior, asymmetric batting/bowling chase stress, monotonicity under rising RRR |
| **Expected Baselines & RAA** | `test_expected_performance.py`, `test_expected_performance_audit.py`, `test_contextual_value.py` | 5-fold out-of-fold calibration & Brier skill scores, run-out attribution rules, RAA conservation |
| **Bayesian Reliability & Selection** | `test_bayesian_reliability.py`, `test_player_selection.py`, `test_phase5_1_audit.py`, `test_model_readiness_audit.py` | Non-zero empirical priors, DerSimonian-Laird $\tau^2$, shrinkage monotonicity, rank integrity, 202/184 Spec-2 eligibility counts |
| **Dashboard Consistency** | `test_dashboard_data.py`, `test_dashboard_consistency.py` | Schema integrity across all 18 dashboard loaders, Plotly figure builds, zero fabricated metrics, exact phase conservation |

Further reading: [docs/RESEARCH_INDEX.md](docs/RESEARCH_INDEX.md) · [docs/research/research_paper.md](docs/research/research_paper.md) · [docs/PHASE_8_2_FINAL_PUBLICATION_VALIDATION.md](docs/PHASE_8_2_FINAL_PUBLICATION_VALIDATION.md)

---

## 8. Author

**Pyadhindi Lakshmi Narasimha Reddy**  
*B.Tech CSE (AI & ML)*  
GitHub: [https://github.com/NANIPRABHAS1302](https://github.com/NANIPRABHAS1302)

<!-- ARCHITECTURE:START -->
## System Architecture

<p align="center"><img src="docs/architecture.svg" width="100%" alt="Advanced System Architecture" /></p>

<details>
<summary>Developer Deep-Dive: Data Contracts &amp; Mermaid Spec</summary>

### Component Data Contracts &amp; Failure Modes

| Layer | Component | Input → Output | Failure / Fallback |
|---|---|---|---|
| Ball-by-Ball Ingestion | **Cricket Delivery Corpus** (`data_ingest.py`) | Raw Cricsheet JSON/CSV -> Validated Parquet/CSV corpus | Drops malformed deliveries and flags schema anomalies before feature extraction |
| Ball-by-Ball Ingestion | **Pressure-Impact Feature Store** (`feature_store.py`) | Parquet/CSV corpus -> Pressure-Impact Feature Matrix | Imputes sparse matchup cells with phase-level league baselines |
| Bayesian Engine | **Bayesian Hierarchical Scorer** (`bayesian_scorer.py`) | Feature Matrix -> Posterior Draws & uncertainty bands | Shrinks low-sample players smoothly toward role/phase priors |
| Auction Strategy & Audit | **IPL 2027 Auction Optimizer** (`auction_optimizer.py`) | Posterior Draws -> Ranked Shortlist JSON | Relaxes secondary role weights if strict budget constraint is infeasible |
| Auction Strategy & Audit | **Automated Audit Suite** (`tests/`) | Pipeline artifacts -> Pass/Fail Audit Gate | Blocks shortlist publication if any invariant or schema assertion fails |
| Interactive UI | **Streamlit Interactive Dashboard** (`app.py`) | Shortlist JSON -> Interactive Plotly views | Loads cached precomputed Parquet snapshots when offline |

### Mermaid Specification (`docs/architecture.mmd`)

```mermaid
flowchart LR
  subgraph ingestion["Ball-by-Ball Ingestion"]
    delivery_corpus[("Cricket Delivery Corpus<br/>[Parquet · CSV · Pandas]<br/>193,988 IPL & T20I deliveries")]
    feature_store["Pressure-Impact Feature Store<br/>[NumPy · Matchup Engine]<br/>Phase · Leverage · Matchups"]
  end
  subgraph bayesian["Bayesian Engine"]
    bayesian_scorer{"Bayesian Hierarchical Scorer<br/>[Empirical Bayes · SciPy]<br/>Posterior impact & uncertainty"}
  end
  subgraph strategy["Auction Strategy & Audit"]
    auction_optimizer["IPL 2027 Auction Optimizer<br/>[LP / Squad Constraints]<br/>Rajasthan Royals squad rules"]
    audit_suite["Automated Audit Suite<br/>[pytest · 16 Suites]<br/>115 passing pytest tests"]
  end
  subgraph ui["Interactive UI"]
    streamlit_ui[("Streamlit Interactive Dashboard<br/>[Streamlit · Plotly]<br/>Player shortlists & valuation")]
  end
  delivery_corpus -->|"Parquet/CSV"| feature_store
  feature_store -->|"Feature Matrix"| bayesian_scorer
  bayesian_scorer -->|"Posterior Draws"| auction_optimizer
  auction_optimizer -.->|"Audit Gate"| audit_suite
  auction_optimizer -->|"Shortlist JSON"| streamlit_ui
  classDef data fill:#3B1F06,stroke:#F59E0B,color:#F8FAFC;
  classDef process fill:#13203A,stroke:#38BDF8,color:#F8FAFC;
  classDef decision fill:#1E1B4B,stroke:#818CF8,color:#F8FAFC;
  classDef error fill:#3F0A0A,stroke:#FF2A2A,color:#F8FAFC;
  classDef output fill:#042F2E,stroke:#10B981,color:#F8FAFC;
  classDef start fill:#064E3B,stroke:#10B981,color:#F8FAFC;
  class delivery_corpus data;
  class feature_store process;
  class bayesian_scorer decision;
  class auction_optimizer process;
  class audit_suite error;
  class streamlit_ui output;
```

</details>
<!-- ARCHITECTURE:END -->