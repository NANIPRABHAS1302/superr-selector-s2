# SupeRR Selector Season 2 — Match-State Reconstruction Methodology

**Document Version:** 1.0.0  
**Phase:** Phase 3 — Pressure Index Engine & Venue-Par Architecture  
**Module:** `src/superr_selector/match_state.py`  
**Test Suite:** `tests/test_match_state.py`  
**Primary Dataset:** `data/processed/match_state_features.csv` (193,988 rows, 81 columns)  
**Generated Date:** 2026-11-18  

---

## 1. Executive Summary & Objective

In modern cricket analytics, player performance cannot be credibly evaluated without reconstructing the discrete situational match state preceding each ball. Evaluating a boundary scored when needing 12 off 6 balls in the same manner as a boundary scored in a low-stakes blowout introduces severe survivorship and selection bias.

Phase 3 implements a rigorous, physics-based, ball-by-ball match state reconstruction engine across all **193,988 official IPL and T20I standard-innings deliveries**.

### Core Architecture & Invariants
1. **Pre-Delivery vs. Post-Delivery States:** Every metric is decomposed into its pre-ball state (`before`) and post-ball state (`after`). Situational pressure is strictly evaluated using the pre-ball state to guarantee zero performance leakage.
2. **True Ball Accounting:** Legal balls consumed are calculated strictly using `is_legal_delivery`. Wides and no-balls do not advance the legal balls count or consume balls remaining.
3. **Dynamic Legal Limits:** The engine incorporates actual legal delivery limits from `matches_cleaned.csv` (accounting for rain reductions to 30–114 balls and 119-ball IPL overs).
4. **Target Integrity:** Unresolved DLS matches (`20182, 23674, 24822, 28334`) are preserved with null targets rather than fabricated estimates.

---

## 2. Match State Reconstruction Mechanics

### A. Cumulative Score & Wicket Tracking
For each `(match_id, innings)` sorted deterministically by `['overid', 'over_ball_num', 'innings_ball_num']`:

$$\text{score\_before}_t = \sum_{i=1}^{t-1} \text{total\_delivery\_runs}_i, \quad \text{score\_after}_t = \text{score\_before}_t + \text{total\_delivery\_runs}_t$$

$$\text{wickets\_before}_t = \sum_{i=1}^{t-1} \mathbf{1}_{\{\text{is\_wicket}_i = \text{True}\}}, \quad \text{wickets\_after}_t = \text{wickets\_before}_t + \mathbf{1}_{\{\text{is\_wicket}_t = \text{True}\}}$$

$$\text{wickets\_in\_hand\_before}_t = \max(0, 10 - \text{wickets\_before}_t)$$

- **All-Out Innings:** On the 10th wicket delivery, `wickets_before = 9`, `wickets_in_hand_before = 1`, and `wickets_after = 10`. The innings concludes naturally at that ball.

### B. Legal Balls & Resources Remaining
Unlike amateur models that assume every T20 innings consists of 120 legal balls, our engine retrieves `actual_innings_legal_ball_limit` directly from `matches_cleaned.csv`:

$$\text{legal\_balls\_bowled\_after}_t = \text{legal\_balls\_bowled\_before}_t + \mathbf{1}_{\{\text{is\_legal\_delivery}_t = \text{True}\}}$$

$$\text{legal\_balls\_remaining\_before}_t = \max(0, \text{actual\_innings\_legal\_ball_limit} - \text{legal\_balls\_bowled\_before}_t)$$

- **Illegal Ball Invariance:** If a delivery is a wide or no-ball, $\mathbf{1}_{\{\text{is\_legal}_t\}} = 0$. Consequently:
  $$\text{legal\_balls\_remaining\_after}_t = \text{legal\_balls\_remaining\_before}_t$$
  The batting team receives the runs and the extra ball without diminishing their legal-ball resource allocation.
- **Short-Over Accounting:** In IPL matches `14130` and `14164` (IPL 2022), Over 14 contained 5 legal balls due to an on-field umpire miscount. The engine tracks `legal_balls_bowled` up to 119 balls without generating fictitious 120th deliveries.

### C. Current Run Rate (CRR)
The current scoring rate achieved by the batting team before facing delivery $t$:

$$\text{CRR}_t = \begin{cases} 
\frac{\text{score\_before}_t}{\text{legal\_balls\_bowled\_before}_t / 6.0} & \text{if } \text{legal\_balls\_bowled\_before}_t > 0 \\
0.0 & \text{if } \text{legal\_balls\_bowled\_before}_t = 0 
\end{cases}$$

---

## 3. Chasing Dynamics (Innings 2)

### Target Identification
The target required to win the match is derived hierarchically:
1. **Unresolved DLS Matches (4 matches):** If `match_id` $\in \{20182, 23674, 24822, 28334\}$, `target = None` (preserved as null).
2. **Revised Target:** If `revised_target` in `matches_cleaned.csv` is non-null, `target = int(revised_target)`.
3. **Standard Chase:** If `innings == 2`, `target = inn1_final_score + 1`.
4. **Innings 1:** `target = None`.

### Required Runs & Required Run Rate (RRR)
For Innings 2 deliveries with a valid target:

$$\text{required\_runs\_before}_t = \max(0, \text{target} - \text{score\_before}_t)$$

$$\text{RRR}_t = \begin{cases} 
\frac{\text{required\_runs\_before}_t}{\text{legal\_balls\_remaining\_before}_t / 6.0} & \text{if } \text{legal\_balls\_remaining\_before}_t > 0 \\
36.0 & \text{if } \text{legal\_balls\_remaining\_before}_t \le 0 \text{ and } \text{required\_runs}_t > 0 \\
0.0 & \text{if } \text{required\_runs}_t = 0 
\end{cases}$$

- For Innings 1, `required_runs_before` and `required_run_rate_before` are strictly `NaN`.

---

## 4. Phase Classification & Rolling Momentum

### Match Phases
Match phase is mapped directly from the over number (`overid` $\in [1, 20]$):
- **Powerplay:** Overs 1 to 6 (maximum field restrictions, 2 fielders outside 30-yard circle).
- **Middle Overs:** Overs 7 to 15 (consolidation, spin vs. middle-overs accumulation).
- **Death Overs:** Overs 16 to 20 (acceleration, defensive execution, boundary maximization).

### Rolling Momentum Windows
To capture short-term scoring bursts or sudden batting collapses, the engine computes 18-delivery rolling windows (3 overs) strictly preceding the current ball:
- `recent_runs_18b`: Total runs scored by the batting team across the previous 18 deliveries.
- `recent_wkts_18b`: Total wickets lost by the batting team across the previous 18 deliveries.

---

## 5. Match-State Feature Schema (`match_state_features.csv`)

| Column Name | Type | Range / Example | Description |
|:---|:---:|:---:|:---|
| `match_id` | `int64` | `13511` – `55561` | Unique match identifier. |
| `innings` | `int64` | `1`, `2` | Innings number (1 or 2; Super Overs excluded). |
| `overid` | `int64` | `1` – `20` | Over number (1-indexed). |
| `over_ball_num` | `int64` | `1` – `9` | Ball number within over (includes illegal deliveries). |
| `innings_ball_num` | `int64` | `1` – `135` | Sequential delivery counter in innings. |
| `total_innings_score_before` | `int64` | `0` – `287` | Cumulative batting team runs prior to delivery. |
| `total_innings_score_after` | `int64` | `0` – `287` | Cumulative batting team runs after delivery. |
| `wickets_before` | `int64` | `0` – `9` | Wickets lost prior to delivery. |
| `wickets_after` | `int64` | `0` – `10` | Wickets lost after delivery. |
| `wickets_in_hand_before` | `int64` | `1` – `10` | Available wickets remaining prior to delivery. |
| `legal_balls_bowled_before` | `int64` | `0` – `119` | Legal deliveries bowled prior to delivery. |
| `legal_balls_remaining_before` | `float64` | `0.0` – `120.0` | Scheduled legal deliveries remaining. |
| `actual_innings_legal_ball_limit` | `float64` | `30.0` – `120.0` | Maximum legal balls permitted in this innings. |
| `current_run_rate_before` | `float64` | `0.0` – `36.0` | Current scoring rate (runs per 6 legal balls). |
| `target` | `float64` | `33` – `288` | Innings 2 victory target (`NaN` for Inn 1 and unresolved DLS). |
| `required_runs_before` | `float64` | `0.0` – `288.0` | Runs needed to reach target prior to delivery. |
| `required_run_rate_before` | `float64` | `0.0` – `36.0` | Required scoring rate (runs per 6 legal balls remaining). |
| `innings_phase` | `string` | `Powerplay`, `Middle`, `Death` | Match phase classification. |
| `venue_par_runs` | `float64` | `140.0` – `210.0` | Shrunk Leave-One-Out expected first-innings runs. |
| `venue_par_rpo` | `float64` | `7.00` – `10.50` | Shrunk Leave-One-Out expected run rate per over. |
| `recent_runs_18b` | `float64` | `0.0` – `62.0` | Runs scored in previous 18 deliveries. |
| `recent_wkts_18b` | `float64` | `0.0` – `5.0` | Wickets lost in previous 18 deliveries. |
| `is_dls_unresolved` | `bool` | `True`, `False` | True for the 4 matches with omitted DLS metadata. |
