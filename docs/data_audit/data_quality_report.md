# Phase 1 Data-Quality Audit Report — SupeRR Selector Season 2

## Executive Summary

- **VERIFIED Checks:** 8
- **WARNING Checks:** 9
- **FAILED Checks:** 3
- **NOT TESTED Checks:** 1

## All Audit Checks Summary

| Check ID | Category | Dataset | Status | Discrepancies | Summary |
|---|---|---|---|---:|---|
| `CHK-01A` | 1_Row_Column_Counts | `all_6_csvs` | **VERIFIED** | 0 | All 6 CSV files in data/raw/ match exact expected dimensions. |
| `CHK-01B` | 1_Row_Column_Counts | `data/raw vs Data Pack` | **VERIFIED** | 0 | data/raw/ files are identical to Data Pack/ files. |
| `CHK-02A` | 2_Match_ID_Consistency | `matches, playing_eleven, ball_by_ball` | **VERIFIED** | 0 | Every match_id in playing_eleven.csv and ball_by_ball.csv exists in matches.csv. |
| `CHK-02B` | 2_Match_ID_Consistency | `matches vs ball_by_ball & playing_eleven` | **WARNING** | 16 | 16 matches missing from ball_by_ball.csv (all 'Match Abandoned': [31281, 31284, 31288, 32610, 32612, 32622, 36210, 36564, 38797, 40761, 41502, 41503, 42030, 46008, 48513, 50189]); 3 of those also missing from playing_eleven.csv ([36210, 41503, 48513]). Results breakdown: {'Match Abandoned': 16}. |
| `CHK-03A` | 3_Competition_ID_Consistency | `competitions, teams, matches, mapping` | **VERIFIED** | 0 | All comp_id references in teams, matches, and mapping resolve to competitions.csv (141 total). |
| `CHK-03B` | 3_Competition_ID_Consistency | `competitions, teams, matches, mapping` | **WARNING** | 8 | 3 competitions ([2940, 3405, 3473]) have 0 matches in matches.csv; comp_id=2940 is also absent from mapping.csv. teams.csv contains 2 spurious teams for comp_id=1537 (New Zealand in West Indies 2022): Ireland (23) and Sri Lanka (27). Missing from teams.csv: 0. |
| `CHK-04A` | 4_Player_ID_Consistency | `mapping, playing_eleven, ball_by_ball, matches` | **VERIFIED** | 0 | All player_ids in playing_eleven (1082), ball_by_ball (959), and matches captains/MoM resolve to mapping (1217). |
| `CHK-04B` | 4_Player_ID_Consistency | `ball_by_ball vs playing_eleven & mapping` | **WARNING** | 14 | 2 UAE player_ids ([36153, 39444]) appear in 3 matches ([37087, 37092, 37095]) in ball_by_ball.csv but are absent from playing_eleven.csv (which uses alternate IDs 8729/8638). 7 player_names map to 2 player_ids in mapping: {'Abdul Samad': [7446, 6922], 'Bashir Ahmad': [39479, 29833], 'Basil Hameed': [8638, 39444], 'Haider Ali': [7338, 28756], 'Mohammad Ali': [3083, 20229], 'Muhammad Farooq': [27373, 28978], 'Rashid Khan': [4722, 20172]}. 1 ID (4458) differs in spelling ('Aneurin Donald' vs 'AHT Donald'). |
| `CHK-05A` | 5_Delivery_Sequence_Duplicates | `ball_by_ball.csv` | **VERIFIED** | 0 | All 1724 (match_id, innings) groups have strictly contiguous innings_ball_num 1..N and over_ball_num 1..K; sort order by innings_ball_num matches (overid, over_ball_num) identically; raw file is pre-sorted. |
| `CHK-05B` | 5_Delivery_Sequence_Duplicates | `playing_eleven.csv` | **FAILED** | 40 | 40 duplicate (match_id, team_id, player_id) entries occur across Super Over matches [13613, 21176, 28962] because Super Over batting orders were appended as additional rows. |
| `CHK-06A` | 6_Extras_and_Dismissals | `ball_by_ball.csv` | **WARNING** | 4 | Actual columns are extras_type (literal 'None'=189167, wide=7714, legbyes=2748, Overstep=576, byes=529, other=264, Penalty=1), extras1_runs, and extras_2_runs (36 non-zero rows). 4 edge-case/anomalous rows: [{'match_id': 16753, 'innings': 2, 'overid': 6, 'over_ball_num': 4, 'runs': 0, 'extras_type': 'Penalty', 'extras1_runs': 5, 'extras_2_runs': 0}, {'match_id': 17555, 'innings': 1, 'overid': 5, 'over_ball_num': 4, 'runs': 0, 'extras_type': 'None', 'extras1_runs': 0, 'extras_2_runs': 1}, {'match_id': 36097, 'innings': 2, 'overid': 8, 'over_ball_num': 6, 'runs': 0, 'extras_type': 'None', 'extras1_runs': 1, 'extras_2_runs': 0}, {'match_id': 37099, 'innings': 1, 'overid': 14, 'over_ball_num': 1, 'runs': 1, 'extras_type': 'legbyes', 'extras1_runs': 0, 'extras_2_runs': 0}]. |
| `CHK-06B` | 6_Extras_and_Dismissals | `ball_by_ball.csv` | **WARNING** | 15 | is_wicket=True on 10,881 rows across 9 dismissal_type labels (including 'Obstracting the field'=2 vs 'Obstructing the field'=1, both id=10). 1 Retire Out row lacks dismissed_player_id ([{'match_id': 40709, 'innings': 2, 'overid': 19, 'over_ball_num': 5, 'dismissal_type': 'Retire Out', 'striker_id': 3330, 'non_striker_id': 7897}]), and 12 Retired Hurt rows have is_wicket=False with dismissed_player_id populated. |
| `CHK-07A` | 7_Legal_vs_Illegal_Deliveries | `ball_by_ball.csv` | **VERIFIED** | 0 | Exact partition: 192,445 legal deliveries + 8,554 illegal deliveries (7,714 wides + 840 no-balls) = 200,999 total rows. Batter balls (~wide) = 193,285. Note: 1 Penalty row (match_id=16753) is counted as legal in current code. |
| `CHK-08A` | 8_Super_Over_Identification | `matches.csv & ball_by_ball.csv` | **WARNING** | 3 | ball_by_ball.csv records 38 Super Over balls (innings 3: 25, innings 4: 13) across 6 matches [34429, 40725, 45512, 48027, 48029, 50359]. However, 3 Super Over matches in matches.csv ([13613, 21176, 28962]) have NO innings >= 3 deliveries in ball_by_ball.csv (and match [18532] ended 'Match Tied' without a Super Over). |
| `CHK-09A` | 9_DLS_and_Revised_Overs | `matches.csv & src/data_loader.py` | **FAILED** | 50 | CRITICAL BUG: first_inn_revised_overs (25 non-null) and second_inn_revised_overs (25 non-null) store BALLS (e.g., 114 = 19 overs), NOT overs! src/data_loader.py computes max_overs * 6, inflating revised innings to e.g. 684 balls and corrupting RRR/stage_leverage. |
| `CHK-09B` | 9_DLS_and_Revised_Overs | `matches.csv` | **WARNING** | 4 | 4 matches decided by D/L or DLS method ([20182, 23674, 24822, 28334]) have NaN for first_inn_revised_overs, second_inn_revised_overs, and revised_target. |
| `CHK-10A` | 10_Missing_and_Suspicious_Data | `ball_by_ball.csv` | **WARNING** | 66 | bowl_speed uses 0 as missing sentinel (77,861 rows = 38.74%), has 1 negative (-1.0), 22 low (1.32..49.x), and 20 high (>165, max 1456.1). Also 20 rows have runs==4 with is_four=False (all-run/overthrow 4s) and 3 rows have runs==6 with is_six=False. |
| `CHK-10B` | 10_Missing_and_Suspicious_Data | `matches.csv & playing_eleven.csv & ball_by_ball.csv` | **WARNING** | 165 | matches.csv uses 0 for missing man_of_the_match (119 rows) and has 41 null win_team_id (21 No Result, 19 Match Abandoned, 1 Match Tied). 22 matches in ball_by_ball.csv have only Innings 1 (19 No Result, 3 Abandoned), biasing src/data_loader.py venue_par_score downward. playing_eleven.csv has 13 (match_id, team_id) groups where played!=0/11/12 and 11 rows (match_id=48512, team_id=25) with is_played=True but null batting_order. |
| `CHK-11A` | 11_Existing_Outputs_Provenance | `outputs/synthetic_sample_data.csv & outputs/tables/*.csv` | **VERIFIED** | 0 | Despite its filename, outputs/synthetic_sample_data.csv is NOT synthetic: src/bayesian_scorer.py generates it directly from real competition data (top 15 batters + top 15 bowlers). |
| `CHK-11B` | 11_Existing_Outputs_Provenance | `run_all.py & outputs/SupeRR_Selector_S2_Methodology_Report.md` | **FAILED** | 2 | run_all.py hardcodes '883 matches' (16 have 0 balls) and 'N = 50,250 balls' (actual PI>=0.65 rows from pipeline = 50,138), and existing rankings inherit the revised_overs*6 bug. |
| `CHK-11C` | 11_Existing_Outputs_Provenance | `app/warroom_dashboard.py & outputs/figures/*.png` | **NOT TESTED** | 0 | app/warroom_dashboard.py was inspected statically (reads real-data CSVs from outputs/tables/); interactive Streamlit server rendering was not executed during Phase 1 data audit. |

## Key Technical Findings

### 1. Extras & Legal/Illegal Delivery Mapping (`ball_by_ball.csv`)
- Total deliveries: **200,999**
- Legal deliveries: **192,445**
- Illegal deliveries: **8,554** (`wide`: 7,714, `Overstep`: 576, `other`: 264)
- Batter balls faced (`~wide`): **193,285**
- Raw `extras_type` counts: `{'None': 189167, 'wide': 7714, 'legbyes': 2748, 'Overstep': 576, 'byes': 529, 'other': 264, 'Penalty': 1}`
- Anomalous extras rows (4): `[{'match_id': 16753, 'innings': 2, 'overid': 6, 'over_ball_num': 4, 'runs': 0, 'extras_type': 'Penalty', 'extras1_runs': 5, 'extras_2_runs': 0}, {'match_id': 17555, 'innings': 1, 'overid': 5, 'over_ball_num': 4, 'runs': 0, 'extras_type': 'None', 'extras1_runs': 0, 'extras_2_runs': 1}, {'match_id': 36097, 'innings': 2, 'overid': 8, 'over_ball_num': 6, 'runs': 0, 'extras_type': 'None', 'extras1_runs': 1, 'extras_2_runs': 0}, {'match_id': 37099, 'innings': 1, 'overid': 14, 'over_ball_num': 1, 'runs': 1, 'extras_type': 'legbyes', 'extras1_runs': 0, 'extras_2_runs': 0}]`

### 2. Dismissal Categories & Retired Hurt Tracking
- Total `is_wicket == True` rows: **10,881**
- Who is dismissed by dismissal type: `{'Bowled|striker': 1775, 'Caught|striker': 7557, 'Hit Wicket|striker': 17, 'LBW|striker': 709, 'Obstracting the field|non_striker': 1, 'Obstracting the field|striker': 1, 'Obstructing the field|striker': 1, 'Retire Out|missing_or_other': 1, 'Retire Out|non_striker': 2, 'Retire Out|striker': 3, 'RunOut|non_striker': 271, 'RunOut|striker': 329, 'Stump|striker': 214}`
- Retired Hurt rows (`is_wicket == False` with `dismissed_player_id` populated): **12**
- `Retire Out` missing `dismissed_player_id`: `[{'match_id': 40709, 'innings': 2, 'overid': 19, 'over_ball_num': 5, 'dismissal_type': 'Retire Out', 'striker_id': 3330, 'non_striker_id': 7897}]`
- Typo in source data: `'Obstracting the field'` (2 rows) alongside `'Obstructing the field'` (1 row), both sharing `dismissal_type_id = 10`.

### 3. Super Over Findings
- Matches with `innings >= 3` in `ball_by_ball.csv`: **6** (`[34429, 40725, 45512, 48027, 48029, 50359]`), totaling 38 balls (25 in `innings=3`, 13 in `innings=4`).
- Super Over / Eliminator matches in `matches.csv` missing `innings >= 3` in `ball_by_ball.csv`: **3** (`[13613, 21176, 28962]`).
- Tied match with no Super Over: `[18532]`.
- `playing_eleven.csv` duplicate `(match_id, team_id, player_id)` keys caused by Super Over lineups: **40**.

### 4. DLS & Revised-Overs Critical Finding
- `first_inn_revised_overs` and `second_inn_revised_overs` store **BALLS** (`30.0` to `114.0`, all multiples of 6), **NOT overs**.
- `src/data_loader.py` multiplies these columns by `6`, corrupting `balls_remaining`, `rrr`, and `stage_leverage` in rain-affected matches (`FAILED`).
- 4 matches decided by D/L or DLS method have `NaN` across all revised metadata fields: `[20182, 23674, 24822, 28334]` (`WARNING`).

### 5. Existing Output Provenance
- `outputs/synthetic_sample_data.csv` matches real pipeline Top-15 batters + Top-15 bowlers (`True`): **NOT synthetic data**, despite its filename.
- Existing rankings in `outputs/tables/*.csv` were generated from the real `Data Pack/` CSVs via `run_all.py`, but are **NOT analytically verified** due to the `revised_overs * 6` bug, inclusion of 22 single-innings NR/Abandoned matches in `venue_par_score`, uncleaned `Obstracting` / `Retire Out` / `Penalty` edge cases, and hardcoded `N = 50,250` / `883 matches` claims in the methodology report.
