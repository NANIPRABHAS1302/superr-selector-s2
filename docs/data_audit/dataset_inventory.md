# Dataset Inventory — SupeRR Selector Season 2 (`data/raw/`)

- **Generated (UTC):** `2026-11-18T05:22:33.886294+00:00`
- **Authoritative Directory:** `data\raw`
- **Total Files:** `6`
- **Total Records Across All Files:** `237,170`
- **Total Size:** `42,639,503` bytes
- **Exact SHA-256 Parity with `Data Pack/`:** `True`

## Dataset Summary Table

| Dataset | Rows | Columns | Size (bytes) | Primary Key | Unique PKs | Exact Dup Rows | Dup PKs | Matches `Data Pack/` | SHA-256 (prefix) |
|---|---:|---:|---:|---|---:|---:|---:|---|---|
| `competitions.csv` | 141 | 4 | 7,624 | `(comp_id)` | 141 | 0 | 0 | `True` | `507ceb7189f972d4...` |
| `teams.csv` | 353 | 3 | 6,922 | `(comp_id, team_id)` | 353 | 0 | 0 | `True` | `a65e5922a9b3bf49...` |
| `matches.csv` | 883 | 22 | 123,864 | `(match_id)` | 883 | 0 | 0 | `True` | `bb100ab84b8b9a15...` |
| `playing_eleven.csv` | 28,381 | 9 | 966,287 | `(match_id, team_id, player_id)` | 28,341 | 0 | 40 | `True` | `7517c73722a28d5d...` |
| `competition_team_player_mapping.csv` | 6,413 | 6 | 462,969 | `(comp_id, team_id, player_id)` | 6,413 | 0 | 0 | `True` | `1ded4e42a9336185...` |
| `ball_by_ball.csv` | 200,999 | 33 | 41,071,837 | `(match_id, innings, innings_ball_num)` | 200,999 | 0 | 0 | `True` | `01e2b4379edfbab6...` |

## Scope Details per Dataset

### `competitions.csv`
- **Columns (4):** `comp_id`, `comp_name`, `match_format`, `season`
- **Scope Summary:** `{"match_formats": {"T20I": 134, "T20": 7}, "seasons": {"2024": 33, "2025": 33, "2026": 25, "2022": 25, "2023": 20, "2022/23": 3, "2023/24": 1, "2024/25": 1}}`

### `teams.csv`
- **Columns (3):** `comp_id`, `team_id`, `team_name`
- **Scope Summary:** `{"unique_competitions": 141, "unique_teams": 38}`

### `matches.csv`
- **Columns (22):** `match_id`, `comp_id`, `match_number`, `match_date`, `stage`, `venue_id`, `venue_country`, `home_team_id`, `home_team`, `away_team_id`, `away_team`, `home_team_captain_id`, `away_team_captain_id`, `toss_win_team_id`, `toss_opted`, `man_of_the_match`, `first_inn_revised_overs`, `second_inn_revised_overs`, `revised_target`, `knock_out`, `win_team_id`, `result`
- **Scope Summary:** `{"unique_competitions": 138, "date_min": "2022-01-22", "date_max": "2026-11-01", "stages": {"League": 620, "Others": 226, "Final": 12, "Qualifier": 10, "Super 4": 6, "Eliminator": 5, "Semi Final": 4}}`

### `playing_eleven.csv`
- **Columns (9):** `match_id`, `team_id`, `player_id`, `batting_order`, `is_played`, `is_captain`, `is_wk`, `is_impact`, `is_impact_off`
- **Scope Summary:** `{"unique_matches": 880, "unique_teams": 38, "unique_players": 1082}`

### `competition_team_player_mapping.csv`
- **Columns (6):** `comp_id`, `comp_name`, `team_id`, `team_name`, `player_id`, `player_name`
- **Scope Summary:** `{"unique_competitions": 140, "unique_teams": 38, "unique_players": 1217, "unique_player_names": 1210}`

### `ball_by_ball.csv`
- **Columns (33):** `match_id`, `innings`, `overid`, `over_ball_num`, `innings_ball_num`, `batting_team_id`, `bowling_team_id`, `striker_id`, `striker_name`, `non_striker_id`, `non_striker_name`, `bowler_id`, `bowler_name`, `batting_type`, `bowling_type`, `batting_order`, `runs`, `is_four`, `is_six`, `is_wicket`, `dismissal_type_id`, `dismissal_type`, `dismissed_player_id`, `extras_type`, `extras1_runs`, `extras_2_runs`, `pace_or_spin`, `bowl_speed`, `stroke`, `delivery_style`, `over_or_around`, `on_or_off`, `delivery_ist_time`
- **Scope Summary:** `{"unique_matches": 867, "unique_innings_groups": 1724, "unique_players_all_roles": 959, "legal_deliveries": 192445, "illegal_deliveries": 8554}`
