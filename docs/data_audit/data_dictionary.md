# Data Dictionary — SupeRR Selector Season 2 (`data/raw/`)

- **Generated (UTC):** `2026-11-18T05:22:41.785636+00:00`

> **Critical Schema Warnings Verified in Phase 1:**
> 1. `ball_by_ball.csv` does **NOT** contain `is_wide`, `runs_bat`, `player_out_id`, or `noballs`. Actual columns are `runs`, `extras_type`, `extras1_runs`, `extras_2_runs`, `is_wicket`, `dismissal_type`, `dismissal_type_id`, and `dismissed_player_id`.
> 2. `ball_by_ball.csv['extras_type']` stores literal `'None'` (189,167 rows) rather than empty string; default `pandas.read_csv` converts `'None'` to `NaN`.
> 3. `matches.csv['first_inn_revised_overs']` and `matches.csv['second_inn_revised_overs']` store **BALLS** (e.g., `114.0` = 19 overs), **NOT overs**.

## `competitions.csv` (141 rows x 4 columns)

| # | Column | Dtype | Logical Type | Null / Literal `'None'` | Empty Str | Zeros | Unique | Min | Max | Notes |
|---:|---|---|---|---:|---:|---:|---:|---|---|---|
| 1 | `comp_id` | `int64` | integer | 0 | 0 | 0 | 141 | `1331` | `3787` | Unique competition/series identifier (Primary Key). |
| 2 | `comp_name` | `str` | string | 0 | 0 | 0 | 141 | `Afghanistan in Bangladesh T20I Series 2023` | `Zimbabwe in Sri Lanka T20I Series 2024` | Full competition or bilateral series name. |
| 3 | `match_format` | `str` | string | 0 | 0 | 0 | 2 | `T20` | `T20I` | Format code: 'T20I' (134 competitions) or 'T20' (7 competitions: IPL 2022-2026 + 2 Asia Cup T20 tournaments). |
| 4 | `season` | `str` | string | 0 | 0 | 0 | 8 | `2022` | `2026` | Calendar or split cricket season string (e.g., '2022', '2022/23'). |

## `teams.csv` (353 rows x 3 columns)

| # | Column | Dtype | Logical Type | Null / Literal `'None'` | Empty Str | Zeros | Unique | Min | Max | Notes |
|---:|---|---|---|---:|---:|---:|---:|---|---|---|
| 1 | `comp_id` | `int64` | integer | 0 | 0 | 0 | 141 | `1331` | `3787` | Competition identifier referencing competitions.csv. |
| 2 | `team_id` | `int64` | integer | 0 | 0 | 0 | 38 | `1` | `4444` | Unique team identifier. |
| 3 | `team_name` | `str` | string | 0 | 0 | 0 | 38 | `Afghanistan` | `Zimbabwe` | Official team name (1-to-1 with team_id across 38 teams). |

## `matches.csv` (883 rows x 22 columns)

| # | Column | Dtype | Logical Type | Null / Literal `'None'` | Empty Str | Zeros | Unique | Min | Max | Notes |
|---:|---|---|---|---:|---:|---:|---:|---|---|---|
| 1 | `match_id` | `int64` | integer | 0 | 0 | 0 | 883 | `13511` | `55561` | Unique match identifier (Primary Key). |
| 2 | `comp_id` | `int64` | integer | 0 | 0 | 0 | 138 | `1331` | `3787` | Competition identifier referencing competitions.csv. |
| 3 | `match_number` | `int64` | integer | 0 | 0 | 0 | 75 | `1` | `75` | Match sequence number within the competition. |
| 4 | `match_date` | `str` | string | 0 | 0 | 0 | 686 | `2022-01-22` | `2026-11-01` | Match date in YYYY-MM-DD format. |
| 5 | `stage` | `str` | string | 0 | 0 | 0 | 7 | `Eliminator` | `Super 4` | Tournament stage (League, Others, Qualifier, Eliminator, Semi Final, Final, Super 4). |
| 6 | `venue_id` | `int64` | integer | 0 | 0 | 0 | 98 | `1` | `3692` | Numeric venue identifier. |
| 7 | `venue_country` | `str` | string | 0 | 0 | 0 | 17 | `Australia` | `Zimbabwe` | Host country of the venue. |
| 8 | `home_team_id` | `int64` | integer | 0 | 0 | 0 | 36 | `1` | `4444` | Home team identifier. |
| 9 | `home_team` | `str` | string | 0 | 0 | 0 | 36 | `Afghanistan` | `Zimbabwe` | Home team name. |
| 10 | `away_team_id` | `int64` | integer | 0 | 0 | 0 | 36 | `1` | `4444` | Away team identifier. |
| 11 | `away_team` | `str` | string | 0 | 0 | 0 | 36 | `Afghanistan` | `Zimbabwe` | Away team name. |
| 12 | `home_team_captain_id` | `float64` | float | 44 | 44 | 0 | 89 | `8.0` | `39444.0` | Captain player_id for home team (nullable). |
| 13 | `away_team_captain_id` | `float64` | float | 45 | 45 | 0 | 98 | `8.0` | `39444.0` | Captain player_id for away team (nullable). |
| 14 | `toss_win_team_id` | `float64` | float | 15 | 15 | 0 | 37 | `1.0` | `4444.0` | Team identifier winning the toss (nullable for abandoned matches). |
| 15 | `toss_opted` | `str` | string | 15 | 15 | 0 | 2 | `Batting` | `Fielding` | Toss decision ('Batting' or 'Fielding', nullable). |
| 16 | `man_of_the_match` | `int64` | integer | 0 | 0 | 119 | 293 | `0` | `67864` | Player identifier of Player of the Match; 0 is used as a missing sentinel (119 rows). |
| 17 | `first_inn_revised_overs` | `float64` | float | 858 | 858 | 0 | 13 | `30.0` | `114.0` | IMPORTANT: Stores revised maximum legal BALLS (not overs) for Innings 1 in rain-shortened matches (multiples of 6, e.g., 114 = 19 overs). |
| 18 | `second_inn_revised_overs` | `float64` | float | 858 | 858 | 0 | 12 | `30.0` | `114.0` | IMPORTANT: Stores revised maximum legal BALLS (not overs) for Innings 2 in DLS/rain-shortened matches (multiples of 6, e.g., 114 = 19 overs). |
| 19 | `revised_target` | `float64` | float | 860 | 860 | 0 | 23 | `33.0` | `213.0` | DLS/revised target score for Innings 2 (runs required to win). |
| 20 | `knock_out` | `int64` | integer | 0 | 0 | 852 | 2 | `0` | `1` | Binary knockout indicator (1 for Eliminator/Qualifier/Semi Final/Final; 0 for League/Others/Super 4). |
| 21 | `win_team_id` | `float64` | float | 41 | 41 | 0 | 36 | `1.0` | `4444.0` | Winning team identifier (nullable for No Result, Match Abandoned, and Match Tied without recorded winner). |
| 22 | `result` | `str` | string | 0 | 0 | 0 | 670 | `Afghanistan A Won by 11 runs` | `Zimbabwe Won by 8 wickets` | Text description of match outcome, including D/L or DLS and Super Over / Eliminator outcomes. |

## `playing_eleven.csv` (28,381 rows x 9 columns)

| # | Column | Dtype | Logical Type | Null / Literal `'None'` | Empty Str | Zeros | Unique | Min | Max | Notes |
|---:|---|---|---|---:|---:|---:|---:|---|---|---|
| 1 | `match_id` | `int64` | integer | 0 | 0 | 0 | 880 | `13511` | `55561` | Match identifier referencing matches.csv. |
| 2 | `team_id` | `int64` | integer | 0 | 0 | 0 | 38 | `1` | `4444` | Team identifier referencing teams.csv. |
| 3 | `player_id` | `int64` | integer | 0 | 0 | 0 | 1,082 | `8` | `71727` | Player identifier referencing competition_team_player_mapping.csv. |
| 4 | `batting_order` | `float64` | float | 8,678 | 8,678 | 0 | 13 | `1.0` | `13.0` | Listed batting order position (1..13; missing for non-playing squad members and 1 anomalous XI). |
| 5 | `is_played` | `bool` | boolean | 0 | 0 | 0 | 2 | `False` | `True` | Boolean indicating whether the player appeared in the active playing XI / Impact Player list. |
| 6 | `is_captain` | `object` | string | 8,667 | 8,667 | 0 | 2 | `False` | `True` | Boolean captain indicator (null when is_played is False). |
| 7 | `is_wk` | `object` | string | 8,667 | 8,667 | 0 | 2 | `False` | `True` | Boolean wicketkeeper indicator (null when is_played is False). |
| 8 | `is_impact` | `int64` | integer | 0 | 0 | 27,823 | 2 | `0` | `1` | Binary flag (1/0) indicating an IPL Impact Player brought into the match. |
| 9 | `is_impact_off` | `int64` | integer | 0 | 0 | 27,823 | 2 | `0` | `1` | Binary flag (1/0) indicating an IPL player substituted out via the Impact Player rule. |

## `competition_team_player_mapping.csv` (6,413 rows x 6 columns)

| # | Column | Dtype | Logical Type | Null / Literal `'None'` | Empty Str | Zeros | Unique | Min | Max | Notes |
|---:|---|---|---|---:|---:|---:|---:|---|---|---|
| 1 | `comp_id` | `int64` | integer | 0 | 0 | 0 | 140 | `1331` | `3787` | Competition identifier. |
| 2 | `comp_name` | `str` | string | 0 | 0 | 0 | 140 | `Afghanistan in Bangladesh T20I Series 2023` | `Zimbabwe in Sri Lanka T20I Series 2024` | Competition name. |
| 3 | `team_id` | `int64` | integer | 0 | 0 | 0 | 38 | `1` | `4444` | Team identifier. |
| 4 | `team_name` | `str` | string | 0 | 0 | 0 | 38 | `Afghanistan` | `Zimbabwe` | Team name. |
| 5 | `player_id` | `int64` | integer | 0 | 0 | 0 | 1,217 | `8` | `71727` | Numeric player identifier (1-to-1 with player_name inside mapping, though 7 names have 2 distinct IDs). |
| 6 | `player_name` | `str` | string | 0 | 0 | 0 | 1,210 | `AHT Donald` | `Zuhaid Zubair` | Player full name. |

## `ball_by_ball.csv` (200,999 rows x 33 columns)

| # | Column | Dtype | Logical Type | Null / Literal `'None'` | Empty Str | Zeros | Unique | Min | Max | Notes |
|---:|---|---|---|---:|---:|---:|---:|---|---|---|
| 1 | `match_id` | `int64` | integer | 0 | 0 | 0 | 867 | `13511.0` | `55561.0` | Match identifier referencing matches.csv. |
| 2 | `innings` | `int64` | integer | 0 | 0 | 0 | 4 | `1.0` | `4.0` | Innings number: 1, 2 (regulation), 3, 4 (Super Over innings 1 & 2). |
| 3 | `overid` | `int64` | integer | 0 | 0 | 0 | 20 | `1.0` | `20.0` | 1-indexed over number within the innings (1..20). |
| 4 | `over_ball_num` | `int64` | integer | 0 | 0 | 0 | 13 | `1.0` | `13.0` | 1-indexed delivery sequence within the over including wides/no-balls (1..13). |
| 5 | `innings_ball_num` | `int64` | integer | 0 | 0 | 0 | 136 | `1.0` | `136.0` | 1-indexed continuous delivery sequence within the innings (1..136). |
| 6 | `batting_team_id` | `int64` | integer | 0 | 0 | 0 | 38 | `1.0` | `4444.0` | Team identifier of batting side. |
| 7 | `bowling_team_id` | `int64` | integer | 0 | 0 | 0 | 38 | `1.0` | `4444.0` | Team identifier of bowling side. |
| 8 | `striker_id` | `int64` | integer | 0 | 0 | 0 | 888 | `8.0` | `71727.0` | Player identifier of batter on strike. |
| 9 | `striker_name` | `str` | string | 0 | 0 | 0 | 885 | `Aadil Ansari` | `Zuhaid Zubair` | Name of batter on strike. |
| 10 | `non_striker_id` | `int64` | integer | 0 | 0 | 0 | 867 | `8.0` | `68410.0` | Player identifier of batter at non-striker end. |
| 11 | `non_striker_name` | `str` | string | 0 | 0 | 0 | 864 | `Aadil Ansari` | `Zuhaid Zubair` | Name of batter at non-striker end. |
| 12 | `bowler_id` | `int64` | integer | 0 | 0 | 0 | 647 | `23.0` | `71727.0` | Player identifier of bowler. |
| 13 | `bowler_name` | `str` | string | 0 | 0 | 0 | 646 | `Aadil Ansari` | `Zuhaid Zubair` | Name of bowler. |
| 14 | `batting_type` | `str` | string | 0 | 0 | 0 | 2 | `LHB` | `RHB` | Batter handedness ('RHB' or 'LHB'). |
| 15 | `bowling_type` | `str` | string | 0 | 0 | 0 | 12 | `Left-arm Chinaman` | `Slow left-arm orthodox` | Detailed bowling style string (12 distinct categories). |
| 16 | `batting_order` | `int64` | integer | 0 | 0 | 0 | 13 | `1.0` | `13.0` | Striker's batting order position in the innings (1..13). |
| 17 | `runs` | `int64` | integer | 0 | 0 | 79,387 | 7 | `0.0` | `6.0` | Runs scored off the bat on the delivery (0..6). |
| 18 | `is_four` | `bool` | boolean | 0 | 0 | 0 | 2 | `False` | `True` | Boolean flag for boundary 4 (20 rows have runs==4 with is_four==False). |
| 19 | `is_six` | `bool` | boolean | 0 | 0 | 0 | 2 | `False` | `True` | Boolean flag for boundary 6 (3 rows have runs==6 with is_six==False). |
| 20 | `is_wicket` | `bool` | boolean | 0 | 0 | 0 | 2 | `False` | `True` | Boolean flag indicating a counted wicket on this delivery (False on 12 Retired Hurt rows). |
| 21 | `dismissal_type_id` | `float64` | float | 190,118 | 190,118 | 0 | 8 | `1.0` | `10.0` | Numeric dismissal code (1..6, 9, 10) when is_wicket is True. |
| 22 | `dismissal_type` | `str` | string | 190,118 | 190,118 | 0 | 9 | `Bowled` | `Stump` | Dismissal description (Caught, Bowled, LBW, RunOut, Stump, Hit Wicket, Retire Out, Obstracting the field [typo], Obstructing the field). |
| 23 | `dismissed_player_id` | `float64` | float | 190,107 | 190,107 | 0 | 814 | `8.0` | `71727.0` | Player identifier of dismissed or retired-hurt batter (nullable; also populated on 12 Retired Hurt rows where is_wicket=False, and missing on 1 Retire Out row). |
| 24 | `extras_type` | `str` | string | 189,167 (lit `'None'`: 189,167) | 0 | 0 | 6 | `Overstep` | `wide` | Raw CSV encodes no extras as literal string 'None'. Values: 'None', 'wide', 'legbyes', 'Overstep' (no-ball), 'byes', 'other' (non-overstep no-ball), 'Penalty'. |
| 25 | `extras1_runs` | `int64` | integer | 0 | 0 | 189,167 | 6 | `0.0` | `5.0` | Primary extra runs awarded on the delivery (0..5). |
| 26 | `extras_2_runs` | `int64` | integer | 0 | 0 | 200,963 | 3 | `0.0` | `4.0` | Secondary extra runs on the same delivery (e.g., byes/legbyes off a no-ball; 0, 1, or 4). |
| 27 | `pace_or_spin` | `str` | string | 0 | 0 | 0 | 2 | `Pace` | `Spin` | Coarse bowler classification ('Pace' or 'Spin'). |
| 28 | `bowl_speed` | `float64` | float | 0 | 0 | 77,861 | 1,033 | `-1.0` | `1456.1` | Delivery speed in km/h; 0 is missing sentinel (77,861 rows), -1.0 and extreme values (>165 or <50) also exist. |
| 29 | `stroke` | `str` | string | 6,158 (lit `'None'`: 6,146) | 12 | 0 | 30 | `Backfoot defensive` | `Worked` | Shot description (literal 'None' on 6,146 rows and empty string on 12 rows). |
| 30 | `delivery_style` | `str` | string | 391 (lit `'None'`: 384) | 7 | 0 | 34 | `Angled Away` | `Yorker` | Delivery variation description (literal 'None' on 384 rows and empty string on 7 rows). |
| 31 | `over_or_around` | `str` | string | 407 | 407 | 0 | 2 | `Around` | `Over` | Bowling angle ('Over' or 'Around', 407 missing). |
| 32 | `on_or_off` | `str` | string | 0 | 0 | 0 | 2 | `Off-side` | `On-side` | Line relative to stumps ('Off-side' or 'On-side'). |
| 33 | `delivery_ist_time` | `str` | string | 0 | 0 | 0 | 200,826 | `2022-01-23 00:00:00 UTC` | `2026-11-01 16:50:46 UTC` | Delivery timestamp string (formatted YYYY-MM-DD HH:MM:SS UTC despite column name). |
