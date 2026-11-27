# SupeRR Selector Season 2 — Phase 2.1: Analytical Scope Verification Report

**Document Version:** 1.0.0  
**Phase:** Phase 2.1 — Analytical Scope & Methodology Verification  
**Module:** `src/superr_selector/data_cleaning.py`  
**Test Suite:** `tests/test_scope_verification.py`  
**Generated Date:** 2026-11-18  
**Readiness Verdict:** **PASS — 100% READY FOR PHASE 3 PRESSURE MODELING**

---

## 1. Executive Summary & Scope Boundary

Phase 2.1 establishes rigorous analytical scope boundaries for the SupeRR Selector Season 2 pipeline prior to Phase 3 pressure modeling. The primary research scope focuses exclusively on **Official Indian Premier League (IPL) and Twenty20 International (T20I)** competitions, cleanly separating developmental / secondary fixtures.

### Key Scope Metrics at a Glance
- **Official Scope (IPL + T20I):**
  - **139 Competitions** (5 IPL + 134 T20I)
  - **853 Matches** (371 IPL + 482 T20I)
  - **193,988 Standard-Innings Deliveries** (`innings <= 2`)
  - **26 Super Over Deliveries** (`innings >= 3`)
  - **194,014 Total Official Deliveries**
- **Developmental Scope (Emerging / Rising Stars):**
  - **2 Competitions** (Mens T20 Emerging Teams Asia Cup 2024, Asia Cup Rising Stars 2025)
  - **30 Matches**
  - **6,973 Standard-Innings Deliveries**
  - **12 Super Over Deliveries**
  - **6,985 Total Developmental Deliveries**
- **Total Combined Dataset:**
  - **141 Competitions | 883 Matches | 200,961 Standard Deliveries | 38 Super Over Deliveries | 200,999 Total Deliveries**

---

## 2. Official Competition Filtering & Delivery Reconciliation

Every reference delivery count has been independently audited and reconciled against the underlying database:

| Metric | Reference Audited Count | Verified Pipeline Count | Discrepancy | Verification Status |
|:---|:---:|:---:|:---:|:---:|
| **Total Raw Deliveries** | 200,999 | **200,999** | 0 | **VERIFIED** |
| **All Standard-Innings Deliveries** | 200,961 | **200,961** | 0 | **VERIFIED** |
| **Official IPL + T20I (Pre-SO Exclusion)** | 194,014 | **194,014** | 0 | **VERIFIED** |
| **Official IPL + T20I Standard Deliveries** | 193,988 | **193,988** | 0 | **VERIFIED** |
| **Developmental-Competition Deliveries** | 6,985 | **6,985** | 0 | **VERIFIED** |
| **Developmental Standard Deliveries** | 6,973 | **6,973** | 0 | **VERIFIED** |
| **Official Super Over Deliveries** | 26 | **26** | 0 | **VERIFIED** |
| **Developmental Super Over Deliveries** | 12 | **12** | 0 | **VERIFIED** |
| **All Super Over Deliveries** | 38 | **38** | 0 | **VERIFIED** |

### Verified Subsets & Output Artifacts
To ensure analytical purity, Phase 2.1 partitions the data into separate, immutable processed datasets:
1. `data/processed/official_ipl_t20i_deliveries.csv` (**193,988 rows**, 52 columns): Authoritative analytical delivery dataset for Phase 3 pressure modeling.
2. `data/processed/developmental_deliveries.csv` (**6,985 rows**, 52 columns): Preserved emerging-team fixtures for auxiliary talent scouting.
3. `data/processed/official_super_over_deliveries.csv` (**26 rows**, 52 columns): Official extra-innings deliveries preserved for specialized clutch analysis.
4. `data/processed/competition_scope_summary.csv` and `outputs/cleaning/competition_scope_summary.csv` (**141 rows**, 16 columns): Full tabular audit roll-up per competition.

---

## 3. Venue-Par Validation (820 Eligible Matches)

### Scope Partition of Venue-Par Eligible Matches
Across the 883 matches, exactly **820 matches** meet the strict empirical criteria for standard 20-over venue par estimation:

| Competition Scope | Total Matches | Venue-Par Eligible | Venue-Par Excluded | Eligibility Rate |
|:---|:---:|:---:|:---:|:---:|
| **Official IPL** | 371 | **358** | 13 | 96.5% |
| **Official T20I** | 482 | **432** | 50 | 89.6% |
| **Developmental** | 30 | **30** | 0 | 100.0% |
| **Total** | **883** | **820** | **63** | **92.9%** |

### Legal Deliveries Distribution in Eligible Innings 1
A foundational requirement of Phase 2.1 is never to assume that every 20-over scheduled match contains 120 legal deliveries:
- **Exactly 120 Legal Deliveries:** **739 matches** (89.9%)
- **$\le 119$ Legal Deliveries:** **81 matches** (10.1%)
  - **Bowled Out for 10 Wickets (79 matches):** Legal deliveries ranged from 76 to 119 balls. These represent completed innings where the batting team used all available wickets.
  - **Umpire Over Shortening (2 matches):** Matches `14130` and `14164` (both IPL 2022) completed all 20 scheduled overs (`inn1_max_over == 20`), but Over 14 contained only 5 legal deliveries (119 balls bowled, 6 and 8 wickets lost). These were properly recognized as full innings without penalty.

### Mutually Exclusive Breakdown of 63 Excluded Matches
The 63 excluded matches break down into four distinct categories:
1. **Match Abandoned (19 matches):**
   - 16 matches had 0 deliveries bowled.
   - 3 matches were called off during Innings 1 (Match `15410`: 21 balls, Match `20226`: 116 balls, Match `21406`: 113 balls).
2. **No Result (21 matches):**
   - 5 matches had a full Innings 1 (120 balls), but Innings 2 was washed out / called off before a result could be formed.
   - 16 matches were called off during a weather-truncated Innings 1.
3. **Rain-Shortened Innings 1 in Completed Matches (15 matches):**
   - Innings 1 scheduled legal ball limits were reduced prior to match commencement (limits ranged from 30 to 114 balls). While these matches produced winners, Innings 1 cannot represent a 20-over baseline.
4. **Incomplete Innings 1 Truncated by Weather in Completed Matches (8 matches):**
   - Matches `15795` (72 balls, 4 wkts), `16754` (90 balls, 5 wkts), `21070` (116 balls, 5 wkts), `23674` (102 balls, 7 wkts), `28046` (117 balls, 7 wkts), `29929` (64 balls, 4 wkts), `30129` (96 balls, 7 wkts), `48679` (72 balls, 6 wkts).

---

## 4. Player Identity Mapping Review

An exhaustive review of all five player ID merges was conducted against match scorecards, playing elevens, and team registries:

### Review Matrix of 5 Merges
| Source ID | Dest ID | Player Name & Team | Match-Level Evidence | Verified vs Inferred | Confidence & Status |
|:---:|:---:|:---|:---|:---:|:---:|
| **39444** | **8638** | **Basil Hameed** (United Arab Emirates) | In matches `37087`, `37092`, `37095` in comp `2670`, ID `39444` bowled 30 balls and faced 34 balls in BBB. In `playing_eleven.csv`, ID `8638` was named in the UAE XI while `39444` was absent. | **Directly Verified** (Scorecard Cross-Reference) | **HIGH / VERIFIED** |
| **36153** | **8729** | **Haider Shah / Syed Haider** (United Arab Emirates) | In matches `37087`, `37092`, `37095` in comp `2670`, ID `36153` faced 49 balls at batting positions 5–6 as WK. In `playing_eleven.csv`, ID `8729` ("Haider Shah") was named in the UAE XI at identical batting positions. | **Directly Verified** (Scorecard Cross-Reference) | **HIGH / VERIFIED** |
| **28978** | **27373** | **Muhammad Farooq** (United Arab Emirates) | ID `28978` appears once in mapping for UAE (comp `2670`), but has **0 PXI rows and 0 BBB rows**. Active player `27373` has 15 PXI matches and 134 BBB deliveries. | **Directly Verified** (Duplicate Roster Pointer) | **HIGH / VERIFIED** |
| **39479** | **29833** | **Bashir Ahmad** (Afghanistan) | ID `39479` appears once in mapping for 'Afghanistan A' (comp `2670`), but has **0 PXI rows and 0 BBB rows**. Active pacer `29833` has 11 PXI matches and 26 BBB deliveries. | **Directly Verified** (Duplicate Roster Pointer) | **HIGH / VERIFIED** |
| **3083** | **20229** | **Mohammad Ali** (Pakistan) | ID `3083` appears once in mapping for Pakistan (comp `2350`), but has **0 PXI rows and 0 BBB rows**. Active pacer `20229` has 9 PXI matches and 45 BBB deliveries. | **Directly Verified** (Duplicate Roster Pointer) | **HIGH / VERIFIED** |

### Crucial Finding for Official Scope
- IDs `39444` and `36153` only bowled/batted in competition `2670` (Mens T20 Emerging Teams Asia Cup 2024, a developmental competition). In official IPL/T20I competitions, `8638` and `8729` were already the authentic source IDs!
- IDs `28978`, `39479`, and `3083` possess zero delivery records across the entire 200,999 dataset.
- **Therefore, exactly ZERO deliveries in the official IPL + T20I dataset (`193,988` rows) were altered or affected by any ambiguous player merge.**

### Strict Homonym Protection
Confirmed that distinct individuals sharing names are kept separate:
- **Abdul Samad:** `7446` (IND / Sunrisers Hyderabad) $\ne$ `6922` (PAK / Peshawar Zalmi).
- **Rashid Khan:** `4722` (AFG / Gujarat Titans) $\ne$ `20172` (NEP / Biratnagar Super Kings).
- **Haider Ali:** `7338` (PAK / Peshawar Zalmi) $\ne$ `28756` (UAE / Emirates Blues).

---

## 5. Delivery Accounting & Integrity Verification

Delivery mechanics in the official IPL + T20I dataset (`193,988` standard deliveries) have been verified:

1. **Arithmetic Runs Parity:**
   `total_delivery_runs == batter_runs_awarded + total_extras_runs` holds for **100% of deliveries (193,988 / 193,988)**.
2. **Delivery Legality Partition:**
   - Legal Deliveries: **`185,692`**
   - Illegal Deliveries: **`8,296`** (`7,472` wides + `824` no-balls)
   - Sum: `185,692 + 8,296 = 193,988` (**100% VERIFIED**)
3. **Wicket Attribution:**
   - Total Wickets: **`10,478`**
   - Bowler-Credited Wickets: **`9,899`**
   - Non-Bowler Dismissals: **`579`** (`571` run-outs + `6` retire-outs + `2` obstructing-the-field)
   - Parity: `9,899 + 579 = 10,478` (**100% VERIFIED**)
4. **Retired Hurt Events:**
   - Exactly **11 events** in the official scope. All have `is_wicket = False` and `is_bowler_wicket = False`.
5. **Deduplication Verification:**
   - Evaluated across unique delivery coordinates `['match_id', 'innings', 'overid', 'over_ball_num', 'innings_ball_num']`.
   - **Zero duplicates exist (0 rows)**. No ball can be double-counted.

---

## 6. Automated Test Suite Results

All 28 tests across the three test modules passed under `.venv312`:

```
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.2.0, pluggy-1.7.0 -- .venv312\Scripts\python.exe
rootdir: [historical-audit-workspace]
configfile: pyproject.toml

tests/test_data_audit.py (11 tests) ...........                          [ 39%]
tests/test_data_cleaning.py (11 tests) ...........                       [ 78%]
tests/test_scope_verification.py (6 tests) ......                        [100%]

============================= 28 passed in 31.59s =============================
```

---

## 7. Readiness Decision for Phase 3

### Verdict: **PASS**

The canonical official dataset `data/processed/official_ipl_t20i_deliveries.csv` (`193,988` deliveries) and the match metadata `data/processed/matches_cleaned.csv` (`883` matches, `820` venue-par eligible) are **verified, reconciled, and 100% ready for Phase 3 Pressure Index Modeling**.

### Transition Guidelines for Phase 3
1. **Primary Analytical Frame:** Use `official_ipl_t20i_deliveries.csv` for player pressure index calculations.
2. **Venue Par Baseline:** Calculate venue par scores using only the 820 matches with `is_venue_par_eligible == True`.
3. **Short-Over Adjustment:** In overs with fewer than 6 legal balls (such as Over 14 in IPL matches 14130 and 14164), utilize actual legal deliveries bowled rather than assuming 6 balls.
4. **Unresolved DLS Guardrail:** For matches with `is_dls_unresolved == True` (Matches `20182`, `23674`, `24822`, `28334`), bypass chase leverage formulas in Innings 2 where target was omitted in raw source.
