# Data Provenance & Responsible Data Handling
## SupeRR Selector Season 2 — Pressure-Based Cricket Player Reliability Analytics

This directory documents the provenance, schema, scope, cleaning protocols, and redistribution policies governing all datasets used in the SupeRR Selector Season 2 research project.

---

## 1. Dataset Overview & Inventory

The project analyzes delivery-level cricket data covering the Indian Premier League (IPL) and official ICC Men's T20 Internationals (T20I) across the five-season cycle from **2022 to 2026**.

### 1.1 Raw Dataset Inventory (`data/raw/`)

The raw competition dataset comprises 6 relational CSV tables totaling **237,170 records** (42.6 MB uncompressed):

| File Name | Record Count | Column Count | Primary Key | Role & Description |
| :--- | :---: | :---: | :--- | :--- |
| `ball_by_ball.csv` | 200,999 | 33 | `(match_id, innings, innings_ball_num)` | Ball-by-ball delivery events including runs, extras, wickets, bowler/batter IDs, and ball speed. |
| `matches.csv` | 883 | 22 | `(match_id)` | Match-level metadata including date, venue, teams, toss decision, knock_out flag, and DLS revisions. |
| `competitions.csv` | 141 | 4 | `(comp_id)` | Tournament definitions specifying format (T20/T20I) and season (2022–2026). |
| `teams.csv` | 353 | 3 | `(comp_id, team_id)` | Mapping of unique franchise and national teams (38 distinct teams) across competitions. |
| `playing_eleven.csv` | 28,381 | 9 | `(match_id, team_id, player_id)` | Lineup data capturing batting order, playing status, captaincy, wicketkeeper, and Impact Player status. |
| `competition_team_player_mapping.csv` | 6,413 | 6 | `(comp_id, team_id, player_id)` | Master roster mapping linking player IDs, player names, teams, and tournament editions. |

Exact SHA-256 integrity parity exists between `data/raw/` and the authoritative raw `Data Pack/`.

---

## 2. Official Scope & Filtering Protocol

The raw dataset contains 200,999 deliveries across 883 matches. To ensure academic rigor and evaluate players under comparable high-performance professional standards, an official analytical scope was established:

### 2.1 Scope Definition
- **Target Competitions**: Indian Premier League (IPL) and official ICC Men's T20 Internationals (T20I).
- **Temporal Boundary**: Seasons 2022 through 2026 (calendar range January 2022 – November 2026).
- **Format Standard**: 20-over per side standard innings.

### 2.2 Exclusions & Partitions

1. **Official Primary Analytical Dataset**:
   - **193,988 standard-innings deliveries** across 819 matches.
   - Sourced from 819 validated IPL and Men's T20I matches.
   - Preserved in `data/processed/official_ipl_t20i_deliveries.csv`.

2. **Developmental & Non-Target Exclusions**:
   - **6,985 deliveries** across 47 matches.
   - Consists of associate sub-regional qualifying tournaments, women's developmental fixtures, or incomplete non-target competitions outside the authorized scope.
   - Isolated and preserved in `data/processed/developmental_deliveries.csv` and documented in `data/processed/match_exclusion_log.csv`.

3. **Super Over Isolation**:
   - **26 official Super Over deliveries** across 2 tiebreaker matches (match IDs 235 and 665).
   - Super Overs are isolated into `data/processed/official_super_over_deliveries.csv`.
   - Super Over deliveries are assigned maximal pressure ($PI = 1.00$) but excluded from standard 20-over rate metrics to prevent run-rate and dot-ball distortions.

4. **Unresolved Duckworth-Lewis-Stern (DLS) Matches**:
   - Four rain-curtailed matches feature revised overs and targets (match IDs 578, 622, 691, 749).
   - Rather than discarding valid deliveries, the match-state engine accounts for revised overs and revised targets dynamically in the Required Run Rate ($RRR$) calculation.

---

## 3. Data Cleaning & Standardization Protocols

All raw inputs undergo a reproducible transformation pipeline implemented in `src/superr_selector/data_cleaning.py`:

1. **Dismissal Type Standardization**:
   - Corrected historical typographical errors in raw data (e.g., `'Obstracting the field'` unified with `'Obstructing the field'`).
   - Mapped dismissal events to binary batter dismissal attribution vs non-batter dismissals (e.g., run outs of non-striker).

2. **Delivery Sequence & Legal Ball Accounting**:
   - Delivery sequences are validated against `overid` (0–19) and `over_ball_num`.
   - Legal deliveries ($N = 185,551$) vs extras/re-bowled balls (wides, no-balls) are strictly differentiated to ensure bowler economy rates and strike rates adhere to MCC Laws of Cricket.

3. **Player Identity Unification**:
   - Master player dictionary built in `data/processed/player_identity_map.csv`.
   - Solved name-collision ambiguities (e.g., multiple players sharing initials or varied transliterations) by enforcing canonical numeric IDs from `competition_team_player_mapping.csv`.

---

## 4. Responsible Data Handling & Redistribution Policy

### 4.1 Intellectual Property & Licensing Status
The data files utilized in this project are governed by the following licensing and redistribution status:
- **Redistribution Permission Not Established**: The raw delivery-level datasets (`ball_by_ball.csv`, `matches.csv`, `competitions.csv`, `teams.csv`, `playing_eleven.csv`, `competition_team_player_mapping.csv`) were provided to registered participants via the Unstop platform for the Rajasthan Royals SupeRR Selector Season 2 competition. The competition terms do not include an affirmative, open-access public redistribution grant. Because affirmative redistribution permission has not been established, raw delivery logs are excluded from version control.
- **Third-Party Terms Unverified**: Underlying commercial match scoring data and player feed intellectual property terms from commercial sports telemetry data providers remain unverified for public open-source distribution.
- **Academic & Research Fair Use of Derivative Outputs**: Authoritative player decision matrices, aggregated performance indices, Empirical Bayes reliability estimates, and statistical figures generated through the project's analytical pipeline are derivative analytical models published under the repository's open research documentation.
- **Strict Exclusion Boundary**: Original competition data continues to be strictly excluded from Git until affirmative redistribution rights are confirmed by the data providers.

### 4.2 Git Repository Hygiene
To comply with data ethics, intellectual property rights, and GitHub repository size guidelines:
- **Large delivery-level files are excluded from Git via `.gitignore`**:
  - `data/raw/*.csv` (raw delivery logs, 42.6 MB)
  - `data/processed/ball_by_ball_cleaned.csv` (60.3 MB)
  - `data/processed/match_state_features.csv` (91.6 MB)
  - `data/processed/official_ipl_t20i_deliveries.csv` (59.2 MB)
  - `data/processed/batting_contextual_value.csv` (20.2 MB)
  - `data/processed/bowling_contextual_value.csv` (20.6 MB)
- **Included in the Git Repository**:
  - Full reproducible Python source code (`src/superr_selector/`).
  - Pre-computed authoritative player decision matrices (`outputs/player_selection/`).
  - Reliability models and diagnostic validation artifacts (`outputs/reliability/`).
  - Metadata summaries (`data/processed/player_identity_map.csv`, `competition_scope_summary.csv`, `match_exclusion_log.csv`).
  - Complete research monographs and test suites.

### 4.3 Sourcing & Reproduction Guide for Authorized Users
If you have authorized access to the original competition data pack:
1. Place the 6 raw CSV files into `data/raw/`:
   - `ball_by_ball.csv`
   - `matches.csv`
   - `competitions.csv`
   - `teams.csv`
   - `playing_eleven.csv`
   - `competition_team_player_mapping.csv`
2. Run the Phase 1 audit script:
   ```powershell
   python scripts/audit_dataset.py
   ```
3. Run the independent reproduction pipeline to reconstruct all processed feature matrices:
   ```powershell
   python scripts/independent_ranking_reproduction.py
   ```
4. Verify full parity by executing the automated test suite:
   ```powershell
   python -m pytest tests/
   ```

---

## 5. Dataset Schema Quick Reference

### `official_ipl_t20i_deliveries.csv` (193,988 rows)
- `match_id` (int): Unique match identifier.
- `innings` (int): Innings number (1 or 2).
- `overid` (int): Over index (0–19).
- `over_ball_num` (int): Ball number within over (1–6+).
- `innings_ball_num` (int): Cumulative ball number in innings.
- `striker_id` / `striker_name` (int/str): Facing batter.
- `bowler_id` / `bowler_name` (int/str): Delivery bowler.
- `runs` (int): Runs scored off bat.
- `is_wicket` (int): Dismissal flag.
- `is_legal_delivery` (bool): False for wides/no-balls.
- `pace_or_spin` (str): Bowling classification (`Pace` or `Spin`).
