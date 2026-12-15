# SupeRR Selector Season 2 (`superr-selector-s2`)

**Hierarchical Empirical Bayes cricket reliability & IPL 2027 auction valuation engine — modeling continuous situational pressure across 193,988 IPL & Men's T20I deliveries with 95% lower-bound uncertainty ranking and a 7-page Streamlit War Room.**

[![CI](https://github.com/NANIPRABHAS1302/superr-selector-s2/actions/workflows/ci.yml/badge.svg)](https://github.com/NANIPRABHAS1302/superr-selector-s2/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/NANIPRABHAS1302/superr-selector-s2?color=E11D48&label=release)](https://github.com/NANIPRABHAS1302/superr-selector-s2/releases/tag/v1.0.0)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Pytest](https://img.shields.io/badge/Pytest-115%20Audits%20(54%20CI)-16A34A)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[**Interactive Case Study ↗**](https://naniprabhas1302.github.io/projects/superr-selector-s2/) · [**Model Card**](docs/MODEL_CARD.md) · [**Research Paper**](docs/research/research_paper.md)

---

## Live War Room Dashboard Preview

*Headless Playwright capture of the 7-page Streamlit War Room (`app/warroom_dashboard.py`), runnable out-of-the-box from precomputed decision matrices under `outputs/`.*

![SupeRR Selector Season 2 Streamlit War Room Dashboard](docs/media/warroom-preview.png)

<details>
<summary><strong>300-DPI Publication Figures (Pressure Surface &amp; Empirical Bayes Funnel)</strong></summary>

<br />

<p align="center">
  <img src="outputs/figures/pressure_vs_rrr.png" width="49%" alt="Asymmetric 2nd-innings Pressure Index heatmap across RRR and wickets in hand" />
  <img src="outputs/player_selection/figures/batter_performance_uncertainty.png" width="49%" alt="Empirical Bayes posterior means and 95% credible intervals across 824 batters" />
</p>

</details>

---

<!-- ARCHITECTURE:START -->
## System Architecture

<p align="center"><img src="docs/architecture.svg" width="100%" alt="SupeRR Selector Season 2 System Architecture" /></p>

<details>
<summary><strong>Developer Deep-Dive: 9-Stage Pipeline, Data Contracts &amp; Mermaid Spec</strong></summary>

### Component Data Contracts &amp; Failure Modes

| Layer | Component | Input → Output | Failure / Fallback |
| :--- | :--- | :--- | :--- |
| **Ball-by-Ball Ingestion** | **Cricket Delivery Corpus** (`src/superr_selector/data_audit.py`, `data_cleaning.py`) | Raw 6-CSV pack (`237,170` rows / `883` matches) → `193,988` official IPL &amp; Men's T20I deliveries (`819` matches) | Logs excluded developmental/malformed rows in `match_exclusion_log.csv` with SHA-256 parity checks. |
| **Feature &amp; Pressure** | **Match State, Venue Par &amp; Pressure Engine** (`match_state.py`, `venue_par.py`, `pressure_engine.py`) | Validated deliveries → Continuous Pressure Index ($PI \in [0, 1]$) + 5-fold OOF expected runs/dismissals | Empirical Bayes ground priors shrink sparse venues smoothly toward league phase baselines. |
| **Bayesian Engine** | **Hierarchical Empirical Bayes Scorer** (`bayesian_reliability.py`) | Contextual RAA + HP deliveries ($PI \ge 0.65$) → Posterior mean ($\hat{\theta}_i$), SE, 95% CI, reliability ($R_i$), lower bound ($L_i$) | Normal-Normal DerSimonian-Laird shrinkage ($\tau^2_{\text{bat}} = 0.002760$, $\tau^2_{\text{bowl}} = 0.002764$) prevents small-sample overpayments. |
| **Selection &amp; Audit** | **2D Auction Tiering &amp; Pytest Audit Suite** (`player_selection.py`, `tests/`) | Posteriors → Spec-2 shortlists (`202` batters / `184` bowlers) verified across `16` audit modules (`115` tests) | Fails CI if schema invariants, phase conservation, or shrinkage monotonicity break. |
| **Interactive UI** | **7-Page Streamlit War Room** (`app/warroom_dashboard.py`) | Precomputed `outputs/` CSV/JSON artifacts → Interactive Plotly scouting &amp; valuation dashboards | Clean-clone ready without requiring proprietary raw CSV redistribution. |

### Mermaid Specification (`docs/architecture.mmd`)

```mermaid
flowchart LR
  subgraph ingestion["Ball-by-Ball Ingestion"]
    delivery_corpus[("Cricket Delivery Corpus<br/>[CSV · Pandas]<br/>193,988 IPL & T20I deliveries")]
    feature_store["Pressure-Impact Feature Store<br/>[NumPy · OOF Baselines]<br/>PI in [0, 1] · Venue Par Shrinkage"]
  end
  subgraph bayesian["Bayesian Engine"]
    bayesian_scorer{"Empirical Bayes Scorer<br/>[DerSimonian-Laird · SciPy]<br/>Posterior mean, 95% CI & Lower Bound"}
  end
  subgraph strategy["Auction Strategy & Audit"]
    auction_optimizer["IPL 2027 Auction Tiering<br/>[Spec 2: >=60 HP balls, >=5 matches]<br/>202 Qualified Batters / 184 Bowlers"]
    audit_suite["Automated Audit Suite<br/>[pytest · 16 Suites]<br/>115 total / 54 clean-clone CI"]
  end
  subgraph ui["Interactive UI"]
    streamlit_ui[("Streamlit War Room<br/>[Streamlit · Plotly]<br/>7 interactive pages")]
  end
  delivery_corpus -->|"Cleaned Deliveries"| feature_store
  feature_store -->|"Contextual RAA"| bayesian_scorer
  bayesian_scorer -->|"Posterior Draws"| auction_optimizer
  auction_optimizer -.->|"Audit Gate"| audit_suite
  auction_optimizer -->|"Shortlist Artifacts"| streamlit_ui
```

</details>
<!-- ARCHITECTURE:END -->

---

## Results &amp; Benchmarks

Verified directly from `outputs/player_selection/`, `outputs/reliability/`, and `tests/` (**`115/115`** full local pytest audits across `16` suites; **`54/54` clean-clone CI audits passing in `3.03s`**).

### Corpus, Model &amp; Verification Summary

| Metric | Verified Value | Source |
| :--- | :--- | :--- |
| **Validated Official Corpus** | **`193,988`** deliveries across **`819`** IPL &amp; Men's T20I matches (`2022–2026`, filtered from `237,170` raw rows) | `data_cleaning.py` / `outputs/` |
| **Population &amp; Spec-2 Qualification** | **`824`** batters (**`202`** qualified) · **`596`** bowlers (**`184`** qualified; `>= 60` HP balls, `>= 5` matches) | `player_selection.py` |
| **DerSimonian-Laird Variance ($\tau^2$)** | $\tau^2_{\text{bat}} = 0.002760$ · $\tau^2_{\text{bowl}} = 0.002764$ | `bayesian_reliability.py` |
| **Automated Pytest Audits** | **`115`** total tests (`16` suites) · **`54 passed`** in clean-clone GitHub Actions CI (`3.03s`) | `pytest -v` (`.github/workflows/ci.yml`) |

### Authoritative Top-5 Qualified Batters &amp; Bowlers (Primary Spec 2: $PI \ge 0.65$)

| Discipline | Rank | Player | Post Mean ($\hat{\theta}$) | 95% Credible Interval | Lower Bound ($L_i$) | HP Balls | Reliability ($R$) | Decision Tier |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Batter** | `#1` | **Tim David** | **`+0.1594`** | `[+0.0960, +0.2228]` | `+0.0960` | `467` | `0.6206` | Tier 1: Elite Reliable |
| **Batter** | `#2` | **Suryakumar Yadav** | **`+0.1210`** | `[+0.0784, +0.1637]` | `+0.0784` | `251` | `0.8286` | Tier 1: Elite Reliable |
| **Batter** | `#3` | **Abhishek Sharma** | **`+0.1096`** | `[+0.0624, +0.1567]` | `+0.0624` | `64` | `0.7903` | Tier 1: Elite Reliable |
| **Bowler** | `#1` | **Jasprit Bumrah** | **`+0.1040`** | `[+0.0543, +0.1536]` | `+0.0543` | `372` | `0.7676` | Tier 1: Elite Reliable |
| **Bowler** | `#2` | **Sunil Narine** | **`+0.0949`** | `[+0.0450, +0.1447]` | `+0.0450` | `298` | `0.7658` | Tier 1: Elite Reliable |
| **Bowler** | `#3` | **Rashid Khan** | **`+0.0755`** | `[+0.0320, +0.1190]` | `+0.0320` | `605` | `0.8210` | Tier 1: Elite Reliable |

*(Full Top-10 and population tables live in `outputs/tables/` and `outputs/player_selection/`.)*

---

## Quick Start (3 Commands)

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv && .venv/bin/pip install -r requirements.txt  # Windows: .venv\Scripts\pip install -r requirements.txt

# 2. Launch the 7-page Streamlit War Room immediately from precomputed outputs/ (or docker build -t superr . && docker run -p 8501:8501 superr)
python -m streamlit run app/warroom_dashboard.py

# 3. Run the 54 clean-clone verification audits (run full 115-test suite with local raw CSVs via: pytest -v)
pytest -m "not requires_raw_data and not requires_processed_data" -v
```

---

## Design Decisions &amp; Trade-offs

- **Empirical Bayes Random-Effects Shrinkage Over Raw High-Pressure Averages:** Ranking by conservative 95% lower bound ($L_i = \hat{\theta}_i - 1.96\,\text{SE}_{\text{post}, i}$) explicitly penalizes small-sample hot streaks (preventing auction overpayments) while rewarding proven multi-season performers. *Trade-off:* Emerging uncapped players with `<60` HP balls are conservatively shrunk toward the league prior until they accumulate sample size.
- **Continuous Pressure Index ($PI \in [0, 1]$) vs. Naive "Last-5-Overs" Cutoff:** Combines wicket-collapse risk, venue-adjusted scoring-rate deficit, and stage leverage on every delivery to capture early powerplay collapses and middle-over chases. *Trade-off:* Higher feature-engineering complexity requiring explicit monotonicity audits (`tests/test_pressure_audit.py`).
- **5-Fold Out-of-Fold Expected Surfaces + Venue-Par Shrinkage:** Prevents target leakage when estimating baseline expected runs/wickets per match state and venue. *Trade-off:* Increases full ETL runtime compared to in-sample lookup tables (`run_all.py`).
- **Clean-Clone Precomputed Deliverables (`outputs/`) Separate from Gitignored Raw Competition CSVs:** Respects raw dataset redistribution terms and GitHub's file-size limits while keeping the 7-page dashboard and `54` mathematical/UI pytest checks runnable on any fresh clone. *Trade-off:* Full end-to-end raw re-ingestion (`61` additional tests) requires placing authorized raw CSVs under `data/raw/`.

---

## Limitations &amp; Future Work

- **Proprietary Raw Data Exclusion:** Raw ball-by-ball competition CSVs are excluded via `.gitignore` (see [data/README.md](data/README.md)); clean-clone CI verifies all `54` self-contained mathematical, shrinkage, and dashboard consistency tests.
- **Non-Ball-by-Ball Factors:** Auction bidding also depends on fielding runs saved, injury risk, left/right matchup balance, and overseas-player slot constraints not yet inside the posterior score.
- **Roadmap:** Add player-age trajectory curves and time-decay recency weights (exponential half-life across seasons), integrate auction budget integer linear programming (ILP) squad simulation directly into the Streamlit UI, and benchmark hierarchical MCMC (`PyMC`) against Normal-Normal Empirical Bayes.

---

## Documentation &amp; License

- **Model Card:** [docs/MODEL_CARD.md](docs/MODEL_CARD.md) · **Research Index:** [docs/RESEARCH_INDEX.md](docs/RESEARCH_INDEX.md) · **Citation:** [CITATION.cff](CITATION.cff)
- **License:** Released under the [MIT License](LICENSE).
