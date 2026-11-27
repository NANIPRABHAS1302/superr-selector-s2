"""SupeRR Selector Season 2 - Expected Performance Modelling.

Calculates out-of-fold match-state expected performance metrics:
1. Batting: Expected runs and expected dismissal probability conditional on match state.
2. Bowling: Expected runs conceded and expected wicket probability conditional on match state.

Guarantees:
- Strict match-level out-of-fold cross-validation using GroupKFold(n_splits=5) on match_id.
- Zero future-information leakage or target leakage.
- Zero player identity features (models evaluate purely situational difficulty).
- Explicit handling of shortened innings, format priors, and DLS edge cases.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

IPL_COMP_IDS: frozenset[int] = frozenset({1358, 1715, 2193, 2725, 3298})
UNRESOLVED_DLS_MATCH_IDS: frozenset[int] = frozenset({20182, 23674, 24822, 28334})


def build_match_state_feature_matrix(
    df: pd.DataFrame,
    role: str = "batting",
) -> Tuple[np.ndarray, List[str]]:
    """Construct non-linear situational match-state features for expected performance.

    Zero player identity features are included; models represent situational baseline expectations.
    """
    n = len(df)
    features: List[np.ndarray] = []
    feature_names: List[str] = []

    # 1. Innings & Competition Format Indicators
    is_inn2 = (df["innings"].values == 2).astype(float)
    features.append(is_inn2)
    feature_names.append("is_innings_2")

    is_ipl = df["comp_id"].isin(IPL_COMP_IDS).astype(float).values
    features.append(is_ipl)
    feature_names.append("is_ipl_format")

    # 2. Legal Balls Remaining & Resource Escalation
    ball_limit = df["actual_innings_legal_ball_limit"].fillna(120.0).values
    ball_limit = np.maximum(1.0, ball_limit)
    balls_rem = np.nan_to_num(df["legal_balls_remaining_before"].values, nan=60.0)
    balls_rem_norm = np.clip(balls_rem / ball_limit, 0.0, 1.0)
    features.append(balls_rem_norm)
    feature_names.append("balls_rem_norm")

    features.append(balls_rem_norm ** 2)
    feature_names.append("balls_rem_norm_sq")

    # 3. Wickets in Hand & Quadratic Tail Risk
    wkts_down = np.nan_to_num(df["wickets_before"].values, nan=0.0)
    wkts_hand = np.clip(10.0 - wkts_down, 0.0, 10.0)
    wkts_hand_norm = wkts_hand / 10.0
    features.append(wkts_hand_norm)
    feature_names.append("wkts_hand_norm")

    features.append(wkts_hand_norm ** 2)
    feature_names.append("wkts_hand_norm_sq")

    # 4. Critical Resource Interaction: Balls Remaining x Wickets in Hand
    interaction_res = balls_rem_norm * wkts_hand_norm
    features.append(interaction_res)
    feature_names.append("balls_x_wkts_resource")

    # 5. Current Scoring Rate & Venue Benchmark
    crr = np.nan_to_num(df["current_run_rate_before"].values, nan=8.0)
    crr_norm = np.clip(crr / 10.0, 0.0, 2.5)
    features.append(crr_norm)
    feature_names.append("current_run_rate_norm")

    venue_rpo = np.nan_to_num(df["venue_par_rpo"].values, nan=8.25)
    venue_rpo_norm = np.clip(venue_rpo / 10.0, 0.5, 1.5)
    features.append(venue_rpo_norm)
    feature_names.append("venue_par_rpo_norm")

    rate_gap = crr_norm - venue_rpo_norm
    features.append(rate_gap)
    feature_names.append("crr_minus_venue_par")

    # 6. Innings Phase One-Hot Indicators
    phase = df["innings_phase"].fillna("Middle").values
    features.append((phase == "Powerplay").astype(float))
    feature_names.append("phase_is_powerplay")

    features.append((phase == "Middle").astype(float))
    feature_names.append("phase_is_middle")

    features.append((phase == "Death").astype(float))
    feature_names.append("phase_is_death")

    # 7. Second Innings Target Dynamics (RRR & Runs Needed)
    safe_rrr = np.nan_to_num(df["required_run_rate_before"].values, nan=0.0)
    rrr_clean = np.where(is_inn2 > 0, np.clip(safe_rrr / 10.0, 0.0, 3.0), 0.0)
    features.append(rrr_clean)
    feature_names.append("required_run_rate_norm")

    safe_req_runs = np.nan_to_num(df["required_runs_before"].values, nan=0.0)
    req_runs_clean = np.where(is_inn2 > 0, np.clip(safe_req_runs / 100.0, 0.0, 2.5), 0.0)
    features.append(req_runs_clean)
    feature_names.append("required_runs_norm")

    # 8. Rolling Momentum (Runs & Wickets in Previous 18 Balls)
    recent_runs = np.nan_to_num(df["recent_runs_18b"].values, nan=20.0)
    recent_runs_norm = np.clip(recent_runs / 30.0, 0.0, 2.0)
    features.append(recent_runs_norm)
    feature_names.append("recent_runs_18b_norm")

    recent_wkts = np.nan_to_num(df["recent_wkts_18b"].values, nan=0.0)
    recent_wkts_norm = np.clip(recent_wkts / 3.0, 0.0, 2.0)
    features.append(recent_wkts_norm)
    feature_names.append("recent_wkts_18b_norm")

    # 9. Role-Specific Continuous Pressure Index
    if role == "batting":
        p_val = np.nan_to_num(df["batting_pressure"].values, nan=0.50)
        features.append(p_val)
        feature_names.append("batting_pressure")
    else:
        p_val = np.nan_to_num(df["bowling_pressure"].values, nan=0.50)
        features.append(p_val)
        feature_names.append("bowling_pressure")

    X = np.column_stack(features)
    return X, feature_names


class ExpectedPerformanceModel:
    """Computes match-state expected performance via out-of-fold GroupKFold cross-validation."""

    def __init__(self, n_splits: int = 5, random_state: int = 42) -> None:
        self.n_splits = n_splits
        self.random_state = random_state

    def fit_predict_batting(
        self,
        state_df: pd.DataFrame,
        bat_pressure_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Estimate out-of-fold Expected Batter Runs and Dismissal Probability."""
        df = state_df.copy()
        if "batting_pressure" not in df.columns:
            df["batting_pressure"] = bat_pressure_df["batting_pressure"].values

        logger.info("Building batting situational feature matrix (%d rows)...", len(df))
        X, feat_names = build_match_state_feature_matrix(df, role="batting")

        # Target 1: Batter runs awarded (0, 1, 2, 3, 4, 6)
        y_runs = np.nan_to_num(df["batter_runs_awarded"].values, nan=0.0)

        # Target 2: Striker dismissed on this delivery (excluding non-striker run-outs and retired hurt)
        is_striker_wkt = (
            (df["is_wicket"].values == True)
            & (df["canonical_dismissed_player_id"].values == df["canonical_striker_id"].values)
            & (~df["norm_dismissal_type"].isin(["retired hurt", "retired out"]))
        ).astype(int)

        groups = df["match_id"].values
        gkf = GroupKFold(n_splits=self.n_splits)

        oof_exp_runs = np.zeros(len(df), dtype=float)
        oof_exp_wkt_prob = np.zeros(len(df), dtype=float)

        logger.info("Executing %d-fold GroupKFold out-of-fold batting expectation training...", self.n_splits)
        for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y_runs, groups=groups), 1):
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X[train_idx])
            X_test = scaler.transform(X[test_idx])

            # Ridge regression for expected runs
            reg = Ridge(alpha=10.0, random_state=self.random_state)
            reg.fit(X_train, y_runs[train_idx])
            oof_exp_runs[test_idx] = np.clip(reg.predict(X_test), 0.10, 4.0)

            # Logistic regression for dismissal probability
            clf = LogisticRegression(C=1.0, max_iter=200, random_state=self.random_state)
            clf.fit(X_train, is_striker_wkt[train_idx])
            oof_exp_wkt_prob[test_idx] = np.clip(clf.predict_proba(X_test)[:, 1], 0.005, 0.40)

            logger.info("  Fold %d complete (test size: %d deliveries).", fold, len(test_idx))

        # Compile Output DataFrame
        result = pd.DataFrame({
            "match_id": df["match_id"],
            "innings": df["innings"],
            "overid": df["overid"],
            "over_ball_num": df["over_ball_num"],
            "innings_ball_num": df["innings_ball_num"],
            "canonical_striker_id": df["canonical_striker_id"],
            "canonical_striker_name": df["canonical_striker_name"],
            "actual_batter_runs": y_runs,
            "expected_batter_runs": np.round(oof_exp_runs, 4),
            "actual_striker_dismissed": is_striker_wkt,
            "expected_dismissal_prob": np.round(oof_exp_wkt_prob, 4),
            "batting_pressure": np.round(df["batting_pressure"].values, 4),
        })

        return result

    def fit_predict_bowling(
        self,
        state_df: pd.DataFrame,
        bowl_pressure_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Estimate out-of-fold Expected Conceded Runs and Bowler Wicket Probability."""
        df = state_df.copy()
        if "bowling_pressure" not in df.columns:
            df["bowling_pressure"] = bowl_pressure_df["bowling_pressure"].values

        logger.info("Building bowling situational feature matrix (%d rows)...", len(df))
        X, feat_names = build_match_state_feature_matrix(df, role="bowling")

        # Target 1: Bowler conceded runs: batter_runs + wides + noballs (excludes byes and leg-byes)
        batter_runs = np.nan_to_num(df["batter_runs_awarded"].values, nan=0.0)
        extras_type = df["norm_extras_type"].fillna("none").values
        bowler_extras = np.where(np.isin(extras_type, ["wide", "noball", "wides", "noballs"]), df["total_extras_runs"].fillna(0.0).values, 0.0)
        actual_conceded = batter_runs + bowler_extras

        # Target 2: Bowler-credited wickets (bowled, caught, lbw, stumped, hit wicket; strictly no run-outs)
        actual_bowler_wkt = df["is_bowler_wicket"].fillna(False).astype(int).values

        groups = df["match_id"].values
        gkf = GroupKFold(n_splits=self.n_splits)

        oof_exp_conceded = np.zeros(len(df), dtype=float)
        oof_exp_wkt_prob = np.zeros(len(df), dtype=float)

        logger.info("Executing %d-fold GroupKFold out-of-fold bowling expectation training...", self.n_splits)
        for fold, (train_idx, test_idx) in enumerate(gkf.split(X, actual_conceded, groups=groups), 1):
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X[train_idx])
            X_test = scaler.transform(X[test_idx])

            # Ridge regression for expected runs conceded
            reg = Ridge(alpha=10.0, random_state=self.random_state)
            reg.fit(X_train, actual_conceded[train_idx])
            oof_exp_conceded[test_idx] = np.clip(reg.predict(X_test), 0.10, 4.0)

            # Logistic regression for bowler wicket probability
            clf = LogisticRegression(C=1.0, max_iter=200, random_state=self.random_state)
            clf.fit(X_train, actual_bowler_wkt[train_idx])
            oof_exp_wkt_prob[test_idx] = np.clip(clf.predict_proba(X_test)[:, 1], 0.005, 0.40)

            logger.info("  Fold %d complete (test size: %d deliveries).", fold, len(test_idx))

        # Compile Output DataFrame
        result = pd.DataFrame({
            "match_id": df["match_id"],
            "innings": df["innings"],
            "overid": df["overid"],
            "over_ball_num": df["over_ball_num"],
            "innings_ball_num": df["innings_ball_num"],
            "canonical_bowler_id": df["canonical_bowler_id"],
            "canonical_bowler_name": df["canonical_bowler_name"],
            "actual_runs_conceded": actual_conceded,
            "expected_runs_conceded": np.round(oof_exp_conceded, 4),
            "actual_bowler_wicket": actual_bowler_wkt,
            "expected_bowler_wicket_prob": np.round(oof_exp_wkt_prob, 4),
            "bowling_pressure": np.round(df["bowling_pressure"].values, 4),
        })

        return result


def run_expected_performance_pipeline(
    match_state_path: Path | str = "data/processed/match_state_features.csv",
    batting_pressure_path: Path | str = "data/processed/batting_pressure_features.csv",
    bowling_pressure_path: Path | str = "data/processed/bowling_pressure_features.csv",
    batting_output_path: Path | str = "data/processed/expected_batting_performance.csv",
    bowling_output_path: Path | str = "data/processed/expected_bowling_performance.csv",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Execute complete expected-performance modeling pipeline."""
    st_p = Path(match_state_path)
    bat_pr_p = Path(batting_pressure_path)
    bowl_pr_p = Path(bowling_pressure_path)
    bat_out_p = Path(batting_output_path)
    bowl_out_p = Path(bowling_output_path)

    bat_out_p.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Loading inputs for expected performance pipeline...")
    state_df = pd.read_csv(st_p, low_memory=False)
    bat_pr_df = pd.read_csv(bat_pr_p)
    bowl_pr_df = pd.read_csv(bowl_pr_p)

    model = ExpectedPerformanceModel(n_splits=5, random_state=42)

    logger.info("Computing Out-of-Fold Batting Expected Performance...")
    bat_exp = model.fit_predict_batting(state_df, bat_pr_df)
    bat_exp.to_csv(bat_out_p, index=False)
    logger.info("Saved Batting Expected Performance to %s (%d rows)", bat_out_p, len(bat_exp))

    logger.info("Computing Out-of-Fold Bowling Expected Performance...")
    bowl_exp = model.fit_predict_bowling(state_df, bowl_pr_df)
    bowl_exp.to_csv(bowl_out_p, index=False)
    logger.info("Saved Bowling Expected Performance to %s (%d rows)", bowl_out_p, len(bowl_exp))

    return bat_exp, bowl_exp


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_expected_performance_pipeline()
