"""SupeRR Selector Season 2 - Match-State Reconstruction Engine.

Reconstructs the full dynamic ball-by-ball match state for every delivery:
- Score before and after delivery
- Wickets before and after delivery
- Legal balls bowled and remaining (before and after)
- Actual innings legal-ball limits (accounting for shortened matches and 119-ball overs)
- Current run rate (CRR)
- Target, required runs, and required run rate (RRR) for Innings 2
- Wickets in hand
- Innings phase (Powerplay, Middle, Death)
- Unresolved DLS metadata handling (no synthetic imputation)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Constants
UNRESOLVED_DLS_MATCH_IDS: frozenset[int] = frozenset({20182, 23674, 24822, 28334})


def get_innings_phase(overid: int) -> str:
    """Classify delivery over into standard T20 match phase."""
    if overid <= 6:
        return "Powerplay"
    elif overid <= 15:
        return "Middle"
    else:
        return "Death"


def reconstruct_match_states(
    deliveries_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    comps_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Reconstruct exact ball-by-ball match state across all deliveries.

    Parameters:
    - deliveries_df: Cleaned deliveries (e.g. official_ipl_t20i_deliveries.csv)
    - matches_df: Cleaned matches metadata (matches_cleaned.csv)
    - comps_df: Competitions metadata (competitions.csv)

    Returns:
    - DataFrame with full match-state features aligned 1:1 with input deliveries.
    """
    logger.info("Starting match-state reconstruction for %d deliveries...", len(deliveries_df))
    df = deliveries_df.copy()

    # Ensure deterministic sort order within each match innings
    sort_cols = ["match_id", "innings", "overid", "over_ball_num", "innings_ball_num"]
    df = df.sort_values(sort_cols).reset_index(drop=True)

    # 1. Attach Match & Competition Metadata
    match_meta = matches_df.set_index("match_id")
    df["comp_id"] = df["match_id"].map(match_meta["comp_id"]).astype(int)

    if comps_df is not None:
        comp_meta = comps_df.set_index("comp_id")
        df["match_format"] = df["comp_id"].map(comp_meta["match_format"])
        df["season"] = df["comp_id"].map(comp_meta["season"])
    elif "match_format" not in df.columns:
        # Default IPL vs T20I based on comp_id if comps_df omitted
        ipl_comp_ids = {1358, 1715, 2193, 2725, 3298}
        df["match_format"] = df["comp_id"].apply(lambda cid: "T20" if cid in ipl_comp_ids else "T20I")

    df["venue_id"] = df["match_id"].map(match_meta["venue_id"])
    df["match_date"] = df["match_id"].map(match_meta["match_date"])
    df["knock_out"] = df["match_id"].map(match_meta["knock_out"]).fillna(0).astype(int)

    # Actual legal ball limits per innings from matches_cleaned
    df["first_inn_max_legal_balls"] = df["match_id"].map(match_meta["first_inn_max_legal_balls"])
    df["second_inn_max_legal_balls"] = df["match_id"].map(match_meta["second_inn_max_legal_balls"])

    # 2. Cumulative Runs, Wickets, and Legal Deliveries
    # Binary indicators
    is_leg = df["is_legal_delivery"].astype(int)
    is_wkt = df["is_wicket"].astype(int)
    runs_del = df["total_delivery_runs"].astype(int)

    grp = df.groupby(["match_id", "innings"])

    # Score before & after
    df["total_innings_score_after"] = grp["total_delivery_runs"].cumsum()
    df["total_innings_score_before"] = df["total_innings_score_after"] - runs_del

    # Wickets before & after
    df["wickets_after"] = grp["is_wicket"].cumsum().astype(int)
    df["wickets_before"] = df["wickets_after"] - is_wkt
    df["wickets_in_hand_before"] = np.maximum(0, 10 - df["wickets_before"])
    df["wickets_in_hand_after"] = np.maximum(0, 10 - df["wickets_after"])

    # Legal deliveries bowled before & after
    df["legal_balls_bowled_after"] = grp["is_legal_delivery"].cumsum().astype(int)
    df["legal_balls_bowled_before"] = df["legal_balls_bowled_after"] - is_leg

    # 3. Legal Ball Limit & Balls Remaining
    # Handle actual innings legal ball limit (e.g. 120, or rain shortened 30-114)
    def assign_innings_legal_limit(row: pd.Series) -> Optional[int]:
        if row["innings"] == 1:
            val = row["first_inn_max_legal_balls"]
            return int(val) if pd.notna(val) else 120
        else:
            val = row["second_inn_max_legal_balls"]
            return int(val) if pd.notna(val) else None

    df["actual_innings_legal_ball_limit"] = df.apply(assign_innings_legal_limit, axis=1)

    # Balls remaining (before delivery)
    # Wides and no-balls do NOT consume a legal ball, so legal_balls_remaining_before is invariant
    df["legal_balls_remaining_before"] = np.where(
        df["actual_innings_legal_ball_limit"].notna(),
        np.maximum(0, df["actual_innings_legal_ball_limit"] - df["legal_balls_bowled_before"]),
        np.nan,
    )

    # Balls remaining (after delivery)
    df["legal_balls_remaining_after"] = np.where(
        df["actual_innings_legal_ball_limit"].notna(),
        np.maximum(0, df["actual_innings_legal_ball_limit"] - df["legal_balls_bowled_after"]),
        np.nan,
    )

    # 4. Current Run Rate (CRR) before delivery
    overs_bowled_before = df["legal_balls_bowled_before"] / 6.0
    df["current_run_rate_before"] = np.where(
        df["legal_balls_bowled_before"] > 0,
        df["total_innings_score_before"] / overs_bowled_before,
        0.0,
    )

    # 5. Innings 1 Final Score & Target Calculation
    inn1_mask = df["innings"] == 1
    inn1_final_scores = df[inn1_mask].groupby("match_id")["total_delivery_runs"].sum().to_dict()

    revised_target_map = match_meta["revised_target"].dropna().to_dict()

    def get_match_target(row: pd.Series) -> Optional[int]:
        mid = int(row["match_id"])
        inn = int(row["innings"])
        if inn == 1:
            return None
        # Unresolved DLS matches (metadata omitted in raw source)
        if mid in UNRESOLVED_DLS_MATCH_IDS:
            return None
        # Explicit revised target from matches_cleaned
        if mid in revised_target_map:
            return int(revised_target_map[mid])
        # Standard unrevised target: Innings 1 final score + 1
        if mid in inn1_final_scores:
            return int(inn1_final_scores[mid]) + 1
        return None

    df["target"] = df.apply(get_match_target, axis=1)

    # 6. Required Runs & Required Run Rate (RRR)
    # Only applicable for Innings 2 where target is not null
    runs_needed = np.where(
        df["target"].notna(),
        np.maximum(0, df["target"] - df["total_innings_score_before"]),
        np.nan,
    )
    df["required_runs_before"] = runs_needed

    overs_remaining_before = df["legal_balls_remaining_before"] / 6.0

    def compute_rrr(row: pd.Series) -> Optional[float]:
        if pd.isna(row["required_runs_before"]) or pd.isna(row["legal_balls_remaining_before"]):
            return np.nan
        rem_balls = row["legal_balls_remaining_before"]
        needed = row["required_runs_before"]
        if rem_balls <= 0:
            return 36.0 if needed > 0 else 0.0
        rem_overs = rem_balls / 6.0
        return float(needed / rem_overs)

    df["required_run_rate_before"] = df.apply(compute_rrr, axis=1)

    # 7. Match State Classification & Context Flags
    df["innings_phase"] = df["overid"].apply(get_innings_phase)
    df["is_dls_unresolved"] = df["match_id"].isin(UNRESOLVED_DLS_MATCH_IDS)
    df["is_all_out_innings"] = df.groupby(["match_id", "innings"])["is_wicket"].transform("sum") >= 10

    # 8. Rolling Momentum (Runs and Wickets in Previous 18 Legal Balls)
    # Helps capture sudden collapses or rapid acceleration
    def compute_rolling_momentum(group: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        # Shift by 1 so the current delivery is not included in 'before' momentum
        prev_runs = group["total_delivery_runs"].shift(1).fillna(0)
        prev_wkts = group["is_wicket"].astype(int).shift(1).fillna(0)
        roll_runs_18 = prev_runs.rolling(18, min_periods=1).sum()
        roll_wkts_18 = prev_wkts.rolling(18, min_periods=1).sum()
        return roll_runs_18, roll_wkts_18

    # Vectorized momentum via transform
    df["recent_runs_18b"] = grp["total_delivery_runs"].transform(
        lambda s: s.shift(1).fillna(0).rolling(18, min_periods=1).sum()
    )
    df["recent_wkts_18b"] = grp["is_wicket"].transform(
        lambda s: s.astype(int).shift(1).fillna(0).rolling(18, min_periods=1).sum()
    )

    logger.info("Match-state reconstruction completed successfully (%d rows).", len(df))
    return df


def run_match_state_pipeline(
    deliveries_path: Path | str = "data/processed/official_ipl_t20i_deliveries.csv",
    matches_path: Path | str = "data/processed/matches_cleaned.csv",
    comps_path: Path | str = "data/raw/competitions.csv",
    output_path: Path | str = "data/processed/match_state_features.csv",
) -> pd.DataFrame:
    """Orchestrate match-state feature generation and export."""
    deliv_p = Path(deliveries_path)
    match_p = Path(matches_path)
    comps_p = Path(comps_path)
    out_p = Path(output_path)

    out_p.parent.mkdir(parents=True, exist_ok=True)

    deliv_df = pd.read_csv(deliv_p, low_memory=False)
    matches_df = pd.read_csv(match_p)
    comps_df = pd.read_csv(comps_p) if comps_p.exists() else None

    state_df = reconstruct_match_states(deliv_df, matches_df, comps_df)
    state_df.to_csv(out_p, index=False)
    logger.info("Exported match state features to %s (%d rows, %d cols)", out_p, len(state_df), len(state_df.columns))
    return state_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_match_state_pipeline()
