# SupeRR Selector Season 2 — Unresolved Issues & Data Limitations Log

**Document Version:** 1.0.0  
**Phase:** Phase 2 — Canonical Data Cleaning & Reconciliation  
**Generated Date:** 2026-11-18  

---

## 1. Overview & Policy on Missing Data

In strict compliance with the project's data governance rules:
- **No Silent Imputation:** Missing or omitted metadata is never silently filled with guesses or synthetic values.
- **Explicit Flagging:** All unresolved anomalies, incomplete records, and data omissions are preserved, surfaced with machine-readable boolean flags, and cataloged here.
- **Downstream Guardrails:** Analytical modules in subsequent phases (Phase 3 Pressure Modeling, Phase 4 Bayesian Rating) must implement conditional checks to handle these known limitations gracefully.

---

## 2. Unresolved DLS Matches (Omitted Metadata)

### Description
In `matches.csv`, four matches resulted in a victory determined by Duckworth-Lewis or DLS, but all three relevant metadata columns (`first_inn_revised_overs`, `second_inn_revised_overs`, `revised_target`) are `NaN` / empty in the raw source:

| Match ID | Match Date | Result String | Raw Inn 1 Balls Bowled | Raw Inn 2 Balls Bowled |
|:---|:---|:---|:---:|:---:|
| **20182** | 2023-04-01 | Punjab Kings Won by 7 Runs(D/L Method) | 123 | 99 |
| **23674** | 2023-07-16 | Bangladesh Won by 6 Wickets(D/L Method) | 108 | 103 |
| **24822** | 2023-08-18 | India Won by 2 Runs (DLS method) | 127 | 43 |
| **28334** | 2023-12-31 | New Zealand won by 17runs (DLS Method) | 125 | 93 |

### Root Cause
The match scorecards in the original ingestion feed omitted the final revised target and the revised overs allocation for Innings 2. While the first innings proceeded to near-completion (108 to 127 total deliveries), rain truncated the chase in Innings 2.

### Cleaning Treatment
- `is_dls = True`
- `is_dls_unresolved = True`
- `second_inn_max_legal_balls = None` (preserved as null)
- `revised_target = NaN` (preserved as null)

### Guidance for Downstream Phases
- **Venue Par Estimation:** Matches 20182, 24822, and 28334 had complete first innings and qualify for venue par calculation. Match 23674 had only 102 legal balls in Innings 1 (shortened) and is excluded (`is_venue_par_eligible = False`).
- **Run Chase Pressure Engine:** Because the official DLS revised target was omitted, calculating exact Required Run Rate (RRR) during Innings 2 for these 4 matches is undefined. Downstream models must either:
  1. Skip chase pressure indexing for Innings 2 of these 4 matches, OR
  2. Treat these deliveries as having an indeterminate chase target.

---

## 3. Super Over Delivery Gaps in Source Data

### Description
Nine matches in `matches.csv` concluded with a Super Over or One-over Eliminator:
- **6 matches** contain full delivery records in `ball_by_ball.csv` (innings 3 and 4, totaling 38 deliveries):
  - Matches `34429`, `40725`, `45512`, `48027`, `48029`, `50359`.
- **3 matches** have Super Over result strings but **zero deliveries** in `ball_by_ball.csv`:
  - **Match 13613** (2022-02-13, Australia vs Sri Lanka): "Australia Won the one over Eliminator"
  - **Match 21176** (2023-04-02, Sri Lanka vs New Zealand): "Sri Lanka won the super over"
  - **Match 28962** (2024-01-17, India vs Afghanistan): "India Won Super Over By 10 Runs"
- **1 match** tied without a Super Over:
  - **Match 18532** (2022-11-22, New Zealand vs India): "Match Tied" (rain stopped play with scores level on DLS par).

### Root Cause
The data provider did not log the extra-innings deliveries for matches 13613, 21176, and 28962 in the ball-by-ball feed.

### Cleaning Treatment
- In `matches_cleaned.csv`:
  - `has_super_over = True`
  - `super_over_balls_in_bbb = False`
- Logged in `data/processed/match_exclusion_log.csv` under `SUPER_OVER_MISSING_BALLS`.

### Guidance for Downstream Phases
- Super Overs are excluded from the primary analytical dataset (`ball_by_ball_cleaned.csv`).
- Any isolated Super Over sensitivity analysis must explicitly state that 3 historical Super Overs are missing delivery records in the dataset.

---

## 4. Anomalous Deliveries with Omitted `extras_type`

### Description
Two deliveries in `ball_by_ball.csv` recorded positive extra runs in either `extras1_runs` or `extras_2_runs`, but left `extras_type` as `NaN`:

1. **Match 17555, Innings 1, Over 5, Ball 4 (index 36854):**
   - Striker: 6479 (Harry Brook), Bowler: 4208 (Mohammad Nawaz)
   - `runs = 0`, `extras1_runs = 0`, `extras_2_runs = 1`
   - `extras_type = NaN`
   - *Analysis:* Delivery was ball 4 of 6. The 1 extra run is in secondary extras, typical of legbyes or byes.
   - *Treatment:* Classified as `is_legal_delivery = True`, `total_extras_runs = 1`.

2. **Match 36097, Innings 2, Over 8, Ball 6 (index 107489):**
   - Striker: 4867 (Nicholas Pooran), Bowler: 1916 (Tabraiz Shamsi)
   - `runs = 0`, `extras1_runs = 1`, `extras_2_runs = 0`
   - `extras_type = NaN`
   - *Analysis:* Delivery was ball 6 of 6 in the over. It was counted as a legal ball in the over sequence.
   - *Treatment:* Classified as `is_legal_delivery = True`, `total_extras_runs = 1`.

---

## 5. Short Overs in Real Match Records

### Description
In two standard Indian Premier League (IPL) matches, Over 14 of Innings 1 contains only 5 legal deliveries instead of 6:
- **Match 14130** (2022-04-24, LSG vs MI): Over 14 has 5 balls. Overs 1–13 and 15–20 each have 6 balls. Total Innings 1 legal deliveries: **119**.
- **Match 14164** (2022-05-22, PBKS vs SRH): Over 14 has 5 balls. Overs 1–13 and 15–20 each have 6 balls. Total Innings 1 legal deliveries: **119**.

### Root Cause
Either an on-field umpire error (calling "over" after five balls, an acknowledged rare occurrence in professional cricket) or a single dot ball was missed during real-time score logging.

### Cleaning Treatment
Both matches proceeded through the full 20th over (`inn1_max_over == 20`). Excluding them from venue par would inappropriately discard 119 authentic high-quality competitive deliveries. Our venue-par eligibility rule handles this via:
`inn1_max_over == 20 and inn1_actual_legal_balls >= 118` -> `is_venue_par_eligible = True`.

---

## 6. Matches with Zero Deliveries Bowled

### Description
16 matches in `matches.csv` have `result = 'Match Abandoned'` and **zero rows** in `ball_by_ball.csv`:
- Match IDs: `13526, 13622, 14144, 15309, 15478, 17743, 17749, 17757, 19688, 20241, 28318, 28330, 28332, 40751, 40758, 41967`.

### Cleaning Treatment
- Retained in `matches_cleaned.csv` with `inn1_actual_legal_balls = 0`, `is_abandoned = True`, `is_venue_par_eligible = False`.
- Logged in `data/processed/match_exclusion_log.csv`.
- Zero impact on player statistics as no balls were bowled.

---

## 7. Summary of Preserved Invariants

| Category | Invariant Count | Verified Status |
|:---|:---:|:---:|
| Raw Deliveries Preserved | 200,999 | VERIFIED |
| Standard Cleaned Deliveries | 200,961 | VERIFIED |
| Super Over Deliveries | 38 | VERIFIED |
| Matches Cleaned | 883 | VERIFIED |
| Venue-Par Eligible Matches | 820 | VERIFIED |
| Venue-Par Excluded Matches | 63 | VERIFIED |
| Unresolved DLS Matches Flagged | 4 | VERIFIED |
| Missing Super Over Matches Flagged | 3 | VERIFIED |
| Canonical Player Identities | 1,212 | VERIFIED |
| Preserved Homonyms | 6 | VERIFIED |
