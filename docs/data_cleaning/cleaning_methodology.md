# SupeRR Selector Season 2 — Canonical Data Cleaning & Reconciliation Methodology

**Document Version:** 1.0.0  
**Phase:** Phase 2 — Canonical Data Cleaning & Reconciliation  
**Engine Module:** `src/superr_selector/data_cleaning.py`  
**Test Suite:** `tests/test_data_cleaning.py`  
**Generated Date:** 2026-11-18  

---

## 1. Executive Summary & Architecture

Phase 2 establishes an authoritative, reproducible, and auditable data cleaning layer for the SupeRR Selector Season 2 cricket analytics pipeline. Operating directly on the verified raw inputs in `data/raw/`, this phase normalizes cricket mechanics, reconciles player identities, classifies match integrity, and produces canonical datasets stored separately in `data/processed/`.

### Core Architectural Principles
1. **Raw Immutability:** Never modify or overwrite files in `Data Pack/` or `data/raw/`.
2. **Non-Destructive Transformation:** Retain all 33 original columns in `ball_by_ball.csv` and all 22 original columns in `matches.csv`, appending clean, normalized, and derived attributes alongside them.
3. **Partition Integrity:** Deliveries are strictly partitioned into standard-innings deliveries (`innings <= 2`, 200,961 rows) and Super Over deliveries (`innings >= 3`, 38 rows), summing to exactly the 200,999 raw rows.
4. **No Silent Imputation:** Missing or omitted metadata (such as revised overs in DLS matches) is explicitly flagged as unresolved rather than synthetically filled.
5. **Evidence-Based Identity Resolution:** Players are only merged when corroborated by match-level scorecards and team rosters. Homonyms are strictly protected.

---

## 2. DLS & Revised-Ball Mechanics

### Legal-Ball Limits vs. Overs
A critical finding from Phase 1 confirmed in Phase 2 is that the raw columns `first_inn_revised_overs` and `second_inn_revised_overs` in `matches.csv` record **maximum legal ball limits**, not overs. 

- **Empirical Proof:** All non-null values in these columns are exact multiples of 6 (ranging from 30 to 114), corresponding to 5 to 19 overs.
- **Rule:** **NEVER multiply these fields by 6.** Multiplying by 6 would yield impossible 200-to-600-ball limits in T20 cricket.
- **Standard Allocation:** Unshortened standard T20 matches default to 120 legal balls per innings.

### Normalized Attributes in `matches_cleaned.csv`
- `first_inn_max_legal_balls`: Stores the legal delivery ceiling for Innings 1 (e.g. 114 for a 19-over match, 120 for full matches).
- `second_inn_max_legal_balls`: Stores the legal delivery ceiling for Innings 2.
- `is_dls`: Boolean indicating whether D/L, DLS, or mid-match revised targets were applied (38 matches identified).
- `is_dls_unresolved`: Boolean flagging matches where DLS was applied but target/overs metadata was omitted in the source data.

### Unresolved DLS Matches (Zero Imputation Policy)
Four matches explicitly indicate a D/L or DLS result in their `result` string, yet have `NaN` for `first_inn_revised_overs`, `second_inn_revised_overs`, and `revised_target`:
- **Match 20182** (2023-04-01): Punjab Kings Won by 7 Runs(D/L Method)
- **Match 23674** (2023-07-16): Bangladesh Won by 6 Wickets(D/L Method)
- **Match 24822** (2023-08-18): India Won by 2 Runs (DLS method)
- **Match 28334** (2023-12-31): New Zealand won by 17runs (DLS Method)

**Handling:** `is_dls_unresolved` is set to `True`. The revised fields and targets are preserved as `None` / `NaN`. Downstream pressure models must not assume standard 120-ball chase dynamics for these matches without explicit qualification.

---

## 3. Match Classification & Venue-Par Eligibility

### Incomplete Matches
Across the 883 matches:
- **Abandoned Matches (19):** 16 matches had zero deliveries bowled; 3 matches (15410, 20226, 21406) were abandoned during Innings 1.
- **No Result Matches (21):** 19 matches were called off after Innings 1; 2 matches (17765, 40737) were called off during a truncated chase in Innings 2.
- **Completed Matches (843):** Matches that produced a definitive win or tie/Super Over finish.

### Venue-Par Eligibility Criteria
Estimating an empirical 20-over venue par score requires an uncompromised first-innings baseline. A match is designated as `is_venue_par_eligible = True` if and only if all of the following conditions hold:
1. `is_completed_match == True` (excludes all 19 Abandoned and 21 No Result matches).
2. `first_inn_revised_overs.isna()` (excludes all 18 rain-shortened Innings 1 matches, e.g. 5, 8, or 11 overs).
3. The batting team in Innings 1 had a complete innings:
   - Bowled out for 10 wickets (`inn1_actual_wickets >= 10`), OR
   - Faced full 20 overs (`inn1_actual_legal_balls >= 120`), OR
   - Reached the 20th over with umpire/scorer-shortened over allowances (`inn1_max_over == 20` and `inn1_actual_legal_balls >= 118`, resolving IPL matches 14130 and 14164 where over 14 had 5 legal balls).

**Eligibility Partition:**
- **Eligible for Venue Par:** **820 matches**
- **Excluded from Venue Par:** **63 matches** (logged with exact reasons in `data/processed/match_exclusion_log.csv`)

---

## 4. Player Identity Reconciliation & Homonym Protection

The raw dataset contains 1,217 unique player IDs in `competition_team_player_mapping.csv`. Cross-referencing `playing_eleven.csv` and `ball_by_ball.csv` confirmed that **zero unmapped player IDs** exist outside this set.

### Auditable Mapping Table Schema (`player_identity_map.csv`)
- `source_player_id`: Original raw ID.
- `canonical_player_id`: Consolidated canonical ID.
- `source_player_name`: Original name recorded in source.
- `canonical_player_name`: Authoritative standardized name.
- `evidence`: Detailed justification supporting the merge or preservation.
- `decision`: Action taken (`MERGED`, `STANDARDIZED_NAME`, `HOMONYM_PRESERVED`, `PRESERVED_UNIQUE`).
- `confidence`: Confidence tier (`HIGH`, `MEDIUM`, `LOW`).
- `review_status`: Verification state (`VERIFIED`, `FLAGGED_FOR_REVIEW`).

### Verified Merges (5 Player IDs Merged)
| Source ID | Canonical ID | Player Name | Team | Evidence & Rationale |
|:---|:---|:---|:---|:---|
| **39444** | **8638** | Basil Hameed | UAE | UAE international. ID 39444 bowled/batted in matches 37087, 37092, 37095 in bbb while ID 8638 was named in playing_eleven. |
| **36153** | **8729** | Haider Shah | UAE | UAE wicketkeeper-batter. Recorded as Syed Haider (36153) in bbb for matches 37087, 37092, 37095 while Haider Shah (8729) was in playing_eleven. |
| **28978** | **27373** | Muhammad Farooq | UAE | Split registration. ID 28978 has 0 pxi/bbb rows; ID 27373 has 15 pxi matches and 134 bbb deliveries. |
| **39479** | **29833** | Bashir Ahmad | AFG | Split registration. ID 39479 (Afghanistan A) has 0 pxi/bbb rows; ID 29833 has 11 pxi matches and 26 bbb deliveries. |
| **3083** | **20229** | Mohammad Ali | PAK | Split registration. ID 3083 has 0 pxi/bbb rows; ID 20229 has 9 pxi matches and 45 bbb deliveries. |

### Homonym Protections (Strict Preservation of Distinct Players)
Never merge players sharing names without definitive individual identity proof:
1. **Abdul Samad:**
   - ID `7446`: Indian batter (Sunrisers Hyderabad / Jammu & Kashmir).
   - ID `6922`: Pakistani cricketer (Peshawar Zalmi).
   - *Decision:* Kept completely distinct (`HOMONYM_PRESERVED`).
2. **Rashid Khan:**
   - ID `4722`: Afghan leg-spinner (Gujarat Titans / Afghanistan).
   - ID `20172`: Nepalese cricketer (Biratnagar Super Kings / Nepal).
   - *Decision:* Kept completely distinct (`HOMONYM_PRESERVED`).
3. **Haider Ali:**
   - ID `7338`: Pakistani international batter (Peshawar Zalmi / Islamabad United).
   - ID `28756`: UAE cricketer (Emirates Blues).
   - *Decision:* Kept completely distinct (`HOMONYM_PRESERVED`).

### Standardized Display Names
- ID `4458`: Raw mapping lists `'AHT Donald'`. Standardized to `'Aneurin Donald'`.

**Summary:** 1,217 source player IDs map to **1,212 unique canonical players**.

---

## 5. Extras, Dismissals & Bowling Mechanics

### Delivery Legality Partition
Total raw deliveries: **200,999**.
- **Illegal Deliveries (8,554):**
  - `wide`: 7,714
  - `Overstep` (front-foot no-ball): 576
  - `other` (height, fielding restriction, or bouncer no-balls): 264
- **Legal Deliveries (192,445):**
  - Standard dot/run deliveries (`extras_type = NaN`): 189,167
  - `legbyes`: 2,748
  - `byes`: 529
  - `Penalty`: 1 (Match 16753, Innings 2, Over 6, Ball 4: 5 penalty runs awarded during legal play)
- **Batter-Faced Balls (193,285):** Striker faces all balls except wides (`200,999 - 7,714 = 193,285`).

### Accounting Anomalies Resolved
1. **Match 16753, Inn 2, Over 6.4 (idx 34203):** `Penalty` extras with 5 runs awarded. Delivery was ball 4 of 6 in the over, bowled by Fareed Malik to Harry Tector. Classified as `is_legal_delivery = True`, `total_extras_runs = 5`.
2. **Match 37099, Inn 1, Over 14.1 (idx 113765):** Recorded `extras_type = 'legbyes'`, `runs = 1`, `extras1_runs = 0`. In standard records, legbyes have `runs = 0` (bat) and `extras1_runs = 1`. Normalized to `batter_runs_awarded = 0`, `total_extras_runs = 1`.
3. **Match 17555, Inn 1, Over 5.4 (idx 36854):** `extras_type` is NaN, but `extras_2_runs = 1`. Preserved raw; normalized extras total incorporates the 1 run.
4. **Match 36097, Inn 2, Over 8.6 (idx 107489):** `extras_type` is NaN, but `extras1_runs = 1`. Preserved raw; normalized extras total incorporates the 1 run.

### Dismissals & Bowler Wicket Attribution
Total wickets in raw dataset: **10,881**.
- **Bowler-Credited Wickets (10,272):**
  - `caught`: 7,557
  - `bowled`: 1,775
  - `lbw`: 709
  - `stumped`: 214
  - `hit wicket`: 17
- **Non-Bowler Dismissals (609):**
  - `run out`: 600
  - `retired out`: 6
  - `obstructing the field`: 3 (normalized spelling resolves 2 instances of typo `'Obstracting the field'`)
- **Retired Hurt Events (12):**
  - 12 rows where `is_wicket == False`, `dismissal_type == NaN`, and `dismissed_player_id` is populated. These are non-dismissal medical retirements. `is_retired_hurt = True`, `is_wicket = False`, `is_bowler_wicket = False`.
- **Missing Retire Out Player Resolution:**
  - Match 40709, Innings 2, Over 19.5 (idx 127899): Dismissal type `Retire Out` with missing `dismissed_player_id`. Hardik Pandya (3330) was on strike, Namboori Tilak Varma (7897) was non-striker. Tilak Varma retired out to allow Mitchell Santner (4101) to face the final delivery. Resolved to `canonical_dismissed_player_id = 7897` (`Namboori Tilak Varma`).

---

## 6. Super Over Separation

### Rationale
Super Overs feature fundamentally distorted boundary dynamics, unbounded risk tolerances, and non-standard over limits. Mixing them into regular innings biases venue par and pressure indices.

### Partitioning
- **Standard Analytical Dataset (`data/processed/ball_by_ball_cleaned.csv`):** Exactly **200,961 deliveries** (`innings <= 2`).
- **Super Over Dataset (`data/processed/super_over_deliveries.csv`):** Exactly **38 deliveries** (`innings >= 3`).
- **Total Preservation:** `200,961 + 38 = 200,999` deliveries.

### Source Data Gaps in Super Overs
Nine matches finished via a Super Over or One-over Eliminator.
- **6 matches** have actual ball-by-ball records in BBB: 34429, 40725, 45512, 48027, 48029, 50359 (totaling 38 balls).
- **3 matches** have Super Over results in `matches.csv` but **0 deliveries** recorded for innings >= 3 in `ball_by_ball.csv`:
  - Match 13613 (2022-02-13): Australia Won the one over Eliminator
  - Match 21176 (2023-04-02): Sri Lanka won the super over
  - Match 28962 (2024-01-17): India Won Super Over By 10 Runs
- **1 match** tied without a Super Over:
  - Match 18532 (2022-11-22): Match Tied (New Zealand vs India)
All 4 matches are explicitly tracked in `data/processed/match_exclusion_log.csv`.

---

## 7. Canonical Output Summary

| File Path | Rows | Columns | Purpose |
|:---|:---|:---|:---|
| `data/processed/ball_by_ball_cleaned.csv` | 200,961 | 51 | Primary standard-innings delivery dataset with canonical player IDs and normalized cricket mechanics. |
| `data/processed/super_over_deliveries.csv` | 38 | 51 | Isolated Super Over deliveries for sensitivity analysis. |
| `data/processed/matches_cleaned.csv` | 883 | 39 | Normalized match metadata with legal-ball limits, DLS flags, and venue-par eligibility. |
| `data/processed/player_identity_map.csv` | 1,217 | 8 | Complete auditable player identity reconciliation table. |
| `data/processed/match_exclusion_log.csv` | 70 | 11 | Structured audit log of all excluded, curtailed, and unresolved matches. |
| `outputs/cleaning/cleaning_summary.json` | — | — | Machine-readable JSON summary of all cleaning counts and reconciliation checks. |
| `outputs/cleaning/cleaning_checks.csv` | 9 | 5 | Verification test results table (all 9 checks VERIFIED). |
