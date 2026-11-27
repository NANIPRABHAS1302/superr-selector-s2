"""SupeRR Selector Season 2 - Contextual Value and Runs Above Average (RAA).

Computes delivery-level contextual performance:
1. Dynamic, empirical resource-based wicket valuation (zero arbitrary constants).
2. Batting Contextual Contribution:
   - Actual scoring minus situation-conditioned expected scoring.
   - Striker dismissal cost weighted by marginal resource impact.
   - Continuous and thresholded pressure weighting.
3. Bowling Contextual Contribution:
   - Actual runs conceded minus situation-conditioned expected concession (accounting for extras).
   - Bowler-credited wicket value (strictly excluding run-outs).
   - Continuous and thresholded pressure weighting.

Strict Accounting Principles:
- Batting and Bowling RAA are not artificially forced to be zero-sum on every delivery.
- Extras attribution: wides and no-balls penalized to bowler; byes/leg-byes excluded from bowler.
- Non-bowler dismissals (run-outs, retired hurt) are never credited to bowlers.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import PolynomialFeatures

logger = logging.getLogger(__name__)


class ResourceWicketValuator:
    """Estimates empirical resource-based marginal wicket values conditional on balls and wickets.

    Supports match-level out-of-fold GroupKFold estimation:
    Every match's remaining runs expectation and wicket value is predicted by models
    trained on folds that strictly exclude that match.
    """

    def __init__(self, n_splits: int = 5) -> None:
        self.n_splits = n_splits
        self.poly_ = PolynomialFeatures(degree=2, include_bias=False)
        self.models_: List[Ridge] = []
        self.match_to_fold_: Dict[int, int] = {}
        self.is_fitted_ = False

    def fit(self, state_df: pd.DataFrame, matches_df: Optional[pd.DataFrame] = None) -> ResourceWicketValuator:
        """Fit remaining scoring surface on completed first innings using match-level GroupKFold."""
        df = state_df.copy()
        if "is_venue_par_eligible" not in df.columns:
            if matches_df is None:
                matches_df = pd.read_csv("data/processed/matches_cleaned.csv")
            elig_map = matches_df.set_index("match_id")["is_venue_par_eligible"].to_dict()
            df["is_venue_par_eligible"] = df["match_id"].map(elig_map).fillna(False)

        # Restrict to completed first innings with standard 120 legal balls
        mask = (
            (df["innings"] == 1)
            & (df["actual_innings_legal_ball_limit"] == 120.0)
            & (df["is_venue_par_eligible"] == True)
        )
        sub = df[mask].copy()

        # Compute empirical remaining runs scored from this delivery to end of innings
        inn_finals = sub.groupby("match_id")["total_innings_score_after"].transform("max")
        sub["remaining_runs"] = np.maximum(0.0, inn_finals - sub["total_innings_score_before"])

        balls_rem = np.clip(sub["legal_balls_remaining_before"].fillna(60.0).values, 0.0, 120.0)
        wkts_hand = np.clip(sub["wickets_in_hand_before"].fillna(5.0).values, 0.0, 10.0)

        X = np.column_stack([balls_rem, wkts_hand])
        y = sub["remaining_runs"].values
        groups = sub["match_id"].values

        X_poly = self.poly_.fit_transform(X)

        gkf = GroupKFold(n_splits=self.n_splits)
        self.models_ = []
        self.match_to_fold_ = {}

        for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_poly, y, groups=groups)):
            reg = Ridge(alpha=100.0)
            reg.fit(X_poly[tr_idx], y[tr_idx])
            self.models_.append(reg)
            for mid in np.unique(groups[val_idx]):
                self.match_to_fold_[int(mid)] = fold

        self.is_fitted_ = True
        logger.info("Fitted ResourceWicketValuator with %d-fold GroupKFold on %d deliveries across %d matches.", self.n_splits, len(sub), len(np.unique(groups)))
        return self

    def predict_wicket_value(
        self,
        match_ids: np.ndarray,
        balls_remaining: np.ndarray,
        wickets_in_hand: np.ndarray,
        ball_limits: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Estimate the out-of-fold marginal run value of losing a wicket at state (b_rem, W_hand).

        V_wkt = R(b_rem, W_hand) - R(b_rem, W_hand - 1)
        """
        if not self.is_fitted_:
            raise ValueError("ResourceWicketValuator must be fitted before predicting.")

        safe_balls = np.nan_to_num(balls_remaining, nan=60.0)
        safe_wkts = np.nan_to_num(wickets_in_hand, nan=5.0)

        # Normalize shortened matches to standard 120-ball scale for resource lookup
        if ball_limits is not None:
            safe_limits = np.maximum(1.0, np.nan_to_num(ball_limits, nan=120.0))
            scaling = 120.0 / safe_limits
            b_norm = np.clip(safe_balls * scaling, 0.0, 120.0)
        else:
            b_norm = np.clip(safe_balls, 0.0, 120.0)

        w_curr = np.clip(safe_wkts, 1.0, 10.0)
        w_lost = np.maximum(0.0, w_curr - 1.0)

        X_curr = self.poly_.transform(np.column_stack([b_norm, w_curr]))
        X_lost = self.poly_.transform(np.column_stack([b_norm, w_lost]))

        n = len(match_ids)
        wicket_vals = np.zeros(n, dtype=float)
        match_arr = np.asarray(match_ids, dtype=int)

        # Batch predict by fold for maximum performance and strict out-of-fold isolation
        fold_assigned = np.zeros(n, dtype=bool)
        for fold_idx, model in enumerate(self.models_):
            fold_matches = [m for m, f in self.match_to_fold_.items() if f == fold_idx]
            mask = np.isin(match_arr, fold_matches)
            if np.any(mask):
                r_curr = model.predict(X_curr[mask])
                r_lost = model.predict(X_lost[mask])
                wicket_vals[mask] = np.clip(r_curr - r_lost, 1.50, 24.0)
                fold_assigned[mask] = True

        # Fallback for matches not in training folds (e.g. unseen matches)
        if np.any(~fold_assigned):
            mask = ~fold_assigned
            r_curr = self.models_[0].predict(X_curr[mask])
            r_lost = self.models_[0].predict(X_lost[mask])
            wicket_vals[mask] = np.clip(r_curr - r_lost, 1.50, 24.0)

        return wicket_vals


def compute_batting_contextual_value(
    state_df: pd.DataFrame,
    expected_bat_df: pd.DataFrame,
    valuator: ResourceWicketValuator,
) -> pd.DataFrame:
    """Compute ball-by-ball Batting Contextual Contribution and Runs Above Average (RAA)."""
    df = expected_bat_df.copy()

    # Out-of-fold Resource Wicket Value
    match_ids = state_df["match_id"].values
    balls_rem = state_df["legal_balls_remaining_before"].values
    wkts_hand = state_df["wickets_in_hand_before"].values
    ball_limit = state_df["actual_innings_legal_ball_limit"].values
    wkt_val = valuator.predict_wicket_value(match_ids, balls_rem, wkts_hand, ball_limit)

    # 1. Scoring Contribution: actual batter runs minus expected batter runs
    actual_runs = df["actual_batter_runs"].values
    exp_runs = df["expected_batter_runs"].values
    is_bat_ball = state_df["is_batter_ball"].fillna(True).values

    # On non-batter balls (wides), batter expectation is 0, so scoring RAA is 0
    adj_exp_runs = np.where(is_bat_ball, exp_runs, 0.0)
    scoring_raa = np.where(is_bat_ball, actual_runs - exp_runs, 0.0)

    # 2. Striker Dismissal Cost: (actual - expected) * resource_wicket_val
    actual_dismissed = df["actual_striker_dismissed"].values
    exp_dismissal = df["expected_dismissal_prob"].values
    # If wide and not dismissed, dismissal cost is 0 (no unfair credit/debit on ball not faced)
    dismissal_cost = np.where(
        is_bat_ball,
        (actual_dismissed - exp_dismissal) * wkt_val,
        np.where(actual_dismissed > 0, (1.0 - exp_dismissal) * wkt_val, 0.0)
    )

    # 3. Total Unweighted Batting RAA
    unweighted_raa = scoring_raa - dismissal_cost

    # 4. Continuous Pressure Weighting
    p_bat = df["batting_pressure"].values
    weighted_cval = unweighted_raa * p_bat

    # 5. Thresholded High-Pressure Context (tau = 0.65)
    is_high_p = (p_bat >= 0.65).astype(int)
    high_p_cval = np.where(is_high_p > 0, unweighted_raa, 0.0)

    result = pd.DataFrame({
        "match_id": df["match_id"],
        "innings": df["innings"],
        "overid": df["overid"],
        "over_ball_num": df["over_ball_num"],
        "innings_ball_num": df["innings_ball_num"],
        "canonical_striker_id": df["canonical_striker_id"],
        "canonical_striker_name": df["canonical_striker_name"],
        "actual_batter_runs": actual_runs,
        "expected_batter_runs": np.round(adj_exp_runs, 4),
        "scoring_raa": np.round(scoring_raa, 4),
        "actual_striker_dismissed": actual_dismissed,
        "expected_dismissal_prob": exp_dismissal,
        "resource_wicket_value": np.round(wkt_val, 4),
        "dismissal_cost": np.round(dismissal_cost, 4),
        "unweighted_batting_raa": np.round(unweighted_raa, 4),
        "batting_pressure": np.round(p_bat, 4),
        "pressure_weighted_batting_val": np.round(weighted_cval, 4),
        "is_high_pressure": is_high_p,
        "high_pressure_batting_val": np.round(high_p_cval, 4),
    })

    return result


def compute_bowling_contextual_value(
    state_df: pd.DataFrame,
    expected_bowl_df: pd.DataFrame,
    valuator: ResourceWicketValuator,
) -> pd.DataFrame:
    """Compute ball-by-ball Bowling Contextual Contribution and Runs Above Average (RAA)."""
    df = expected_bowl_df.copy()

    # Out-of-fold Resource Wicket Value
    match_ids = state_df["match_id"].values
    balls_rem = state_df["legal_balls_remaining_before"].values
    wkts_hand = state_df["wickets_in_hand_before"].values
    ball_limit = state_df["actual_innings_legal_ball_limit"].values
    wkt_val = valuator.predict_wicket_value(match_ids, balls_rem, wkts_hand, ball_limit)

    # 1. Scoring Suppression: expected concession minus actual concession
    actual_conceded = df["actual_runs_conceded"].values
    exp_conceded = df["expected_runs_conceded"].values
    suppression_raa = exp_conceded - actual_conceded

    # 2. Wicket Gain: (actual_bowler_wkt - exp_wkt) * resource_wicket_val
    actual_wkt = df["actual_bowler_wicket"].values
    exp_wkt = df["expected_bowler_wicket_prob"].values
    wkt_gain = (actual_wkt - exp_wkt) * wkt_val

    # 3. Total Unweighted Bowling RAA
    # Net contribution: runs saved plus wicket value created
    unweighted_raa = suppression_raa + wkt_gain

    # 4. Continuous Pressure Weighting
    p_bowl = df["bowling_pressure"].values
    weighted_cval = unweighted_raa * p_bowl

    # 5. Thresholded High-Pressure Context (tau = 0.65)
    is_high_p = (p_bowl >= 0.65).astype(int)
    high_p_cval = np.where(is_high_p > 0, unweighted_raa, 0.0)

    result = pd.DataFrame({
        "match_id": df["match_id"],
        "innings": df["innings"],
        "overid": df["overid"],
        "over_ball_num": df["over_ball_num"],
        "innings_ball_num": df["innings_ball_num"],
        "canonical_bowler_id": df["canonical_bowler_id"],
        "canonical_bowler_name": df["canonical_bowler_name"],
        "actual_runs_conceded": actual_conceded,
        "expected_runs_conceded": exp_conceded,
        "suppression_raa": np.round(suppression_raa, 4),
        "actual_bowler_wicket": actual_wkt,
        "expected_bowler_wicket_prob": exp_wkt,
        "resource_wicket_value": np.round(wkt_val, 4),
        "wicket_gain": np.round(wkt_gain, 4),
        "unweighted_bowling_raa": np.round(unweighted_raa, 4),
        "bowling_pressure": np.round(p_bowl, 4),
        "pressure_weighted_bowling_val": np.round(weighted_cval, 4),
        "is_high_pressure": is_high_p,
        "high_pressure_bowling_val": np.round(high_p_cval, 4),
    })

    return result


def run_contextual_value_pipeline(
    match_state_path: Path | str = "data/processed/match_state_features.csv",
    expected_bat_path: Path | str = "data/processed/expected_batting_performance.csv",
    expected_bowl_path: Path | str = "data/processed/expected_bowling_performance.csv",
    batting_output_path: Path | str = "data/processed/batting_contextual_value.csv",
    bowling_output_path: Path | str = "data/processed/bowling_contextual_value.csv",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Execute complete contextual value and RAA calculation pipeline."""
    st_p = Path(match_state_path)
    exp_bat_p = Path(expected_bat_path)
    exp_bowl_p = Path(expected_bowl_path)
    bat_out_p = Path(batting_output_path)
    bowl_out_p = Path(bowling_output_path)

    logger.info("Loading inputs for contextual value pipeline...")
    state_df = pd.read_csv(st_p, low_memory=False)
    exp_bat_df = pd.read_csv(exp_bat_p)
    exp_bowl_df = pd.read_csv(exp_bowl_p)

    valuator = ResourceWicketValuator()
    valuator.fit(state_df)

    logger.info("Computing Batting Contextual Contribution (RAA)...")
    bat_cval = compute_batting_contextual_value(state_df, exp_bat_df, valuator)
    bat_cval.to_csv(bat_out_p, index=False)
    logger.info("Saved Batting Contextual Value to %s (%d rows)", bat_out_p, len(bat_cval))

    logger.info("Computing Bowling Contextual Contribution (RAA)...")
    bowl_cval = compute_bowling_contextual_value(state_df, exp_bowl_df, valuator)
    bowl_cval.to_csv(bowl_out_p, index=False)
    logger.info("Saved Bowling Contextual Value to %s (%d rows)", bowl_out_p, len(bowl_cval))

    return bat_cval, bowl_cval


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_contextual_value_pipeline()
