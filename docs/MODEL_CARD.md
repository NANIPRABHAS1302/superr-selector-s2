# Model Card: SupeRR Selector Season 2 Empirical Bayes Reliability Engine

## 1. Model Details
- **Model Family:** Normal-Normal Hierarchical Empirical Bayes Random-Effects Model (DerSimonian-Laird heterogeneity estimator) coupled with 5-fold Out-of-Fold (OOF) Expected Runs / Dismissal surfaces and a continuous situational Pressure Index ($PI \in [0, 1]$).
- **Version:** `v1.0.0`
- **Owner:** Pyadhindi Lakshmi Narasimha Reddy (`NANIPRABHAS1302`)
- **License:** MIT

## 2. Intended Use & Out-of-Scope Uses
- **Intended Use:** Quantitative cricket player reliability evaluation under high-leverage match states and risk-adjusted IPL 2027 auction tiering (conservative 95% lower-bound ranking $L_i = \hat{\theta}_i - 1.96\,\text{SE}_{\text{post}, i}$).
- **Out-of-Scope Uses:** Real-time sports betting/gambling signals, medical/injury forecasting, or scouting outside Men's T20 / IPL contexts without recalibrating venue pars and prior variance.

## 3. Dataset & Scope
- **Source Corpus:** `193,988` validated official ball-by-ball deliveries across `819` IPL and ICC Men's T20 International matches (`2022–2026`), filtered with auditable exclusion logs from `237,170` raw records (`883` matches).
- **Evaluated Population:** `824` batters and `596` bowlers total; Primary Spec 2 qualification (`>= 60` High-Pressure deliveries with $PI \ge 0.65$ and `>= 5` matches) yields `202` qualified batters and `184` qualified bowlers.
- **Data Governance:** Proprietary raw competition CSVs are excluded from version control (`.gitignore`); pre-computed lightweight analytical summaries and synthetic verification fixtures live under `outputs/`.

## 4. Verified Model Parameters & Audit Metrics
Source: `outputs/reliability/`, `outputs/player_selection/`, and `tests/` (`115` total pytest audits across `16` suites; `54` clean-clone CI tests passing in `3.03s`).

| Component | Verified Value |
| :--- | :--- |
| Batting random-effects variance ($\tau^2_{\text{bat}}$) | `0.002760` |
| Bowling random-effects variance ($\tau^2_{\text{bowl}}$) | `0.002764` |
| Top Qualified Batter (#1, Spec 2) | **Tim David** ($\hat{\theta} = +0.1594$, SE `0.0324`, $L_i = +0.0960$, $R = 0.6206$, `467` HP balls) |
| Top Qualified Bowler (#1, Spec 2) | **Jasprit Bumrah** ($\hat{\theta} = +0.1040$, SE `0.0253`, $L_i = +0.0543$, $R = 0.7676$, `372` HP balls) |
| Automated Audit Coverage | `115/115` full local pytest audits (`54/54` clean-clone CI audits) |

## 5. Limitations & Ethical Considerations
- **Methodology Sensitivity:** Rankings are conditioned on the continuous pressure weighting and Empirical Bayes prior specification; alternative cutoffs are analyzed in `scripts/top10_sensitivity_and_deep_dive.py`.
- **Omitted Context Factors:** Player auction value in practice also depends on fielding impact, injury history, squad balance, overseas slot limits, and age curves not modeled in ball-by-ball RAA.
- **Temporal Drift:** Rule changes (e.g., Impact Player rule, boundary dimensions) shift baseline scoring distributions and require periodic re-estimation of venue pars and OOF surfaces.
