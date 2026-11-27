"""SupeRR Selector Season 2 - Venue-Par Architecture.

Calculates empirical expected first-innings scoring (Venue Par) across venues and formats:
1. Filters exclusively to the 820 verified venue-par eligible completed matches.
2. Implements Hierarchical Empirical Bayes shrinkage to avoid overfitting small-sample venues.
3. Implements strict Leave-One-Match-Out (LOO) par estimation to prevent data leakage.
4. Generates comprehensive venue-par benchmarks and summary statistics.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default empirical Bayes shrinkage parameter (ratio of within-venue to between-venue variance)
DEFAULT_SHRINKAGE_K: float = 5.0


class VenueParModel:
    """Hierarchical empirical Bayes model for estimating venue par and expected run rates."""

    def __init__(
        self,
        shrinkage_k: float = DEFAULT_SHRINKAGE_K,
        min_venue_matches: int = 1,
    ) -> None:
        self.shrinkage_k = shrinkage_k
        self.min_venue_matches = min_venue_matches
        self.format_priors_: Dict[str, float] = {}
        self.format_counts_: Dict[str, int] = {}
        self.venue_stats_: Dict[Tuple[str, int], Dict[str, Any]] = {}
        self.eligible_matches_: Optional[pd.DataFrame] = None

    def fit(self, matches_df: pd.DataFrame, comps_df: Optional[pd.DataFrame] = None) -> VenueParModel:
        """Fit the hierarchical venue par model on eligible completed matches."""
        df = matches_df.copy()

        # Merge format if missing
        if "match_format" not in df.columns:
            if comps_df is not None:
                comp_meta = comps_df.set_index("comp_id")["match_format"].to_dict()
                df["match_format"] = df["comp_id"].map(comp_meta)
            else:
                ipl_cids = {1358, 1715, 2193, 2725, 3298}
                df["match_format"] = df["comp_id"].apply(lambda cid: "T20" if cid in ipl_cids else "T20I")

        # Restrict strictly to venue-par eligible matches
        eligible = df[df["is_venue_par_eligible"] == True].copy()
        self.eligible_matches_ = eligible

        logger.info("Fitting VenueParModel on %d eligible matches across %d venues...", len(eligible), eligible["venue_id"].nunique())

        # 1. Format-level priors
        for fmt, grp in eligible.groupby("match_format"):
            self.format_priors_[str(fmt)] = float(grp["inn1_actual_runs"].mean())
            self.format_counts_[str(fmt)] = len(grp)

        # Global fallback prior
        self.global_prior_ = float(eligible["inn1_actual_runs"].mean())

        # 2. Venue-level statistics per format
        for (fmt, vid), grp in eligible.groupby(["match_format", "venue_id"]):
            n = len(grp)
            raw_mean = float(grp["inn1_actual_runs"].mean())
            raw_std = float(grp["inn1_actual_runs"].std()) if n > 1 else 0.0
            prior = self.format_priors_.get(str(fmt), self.global_prior_)

            # James-Stein / Empirical Bayes weight
            weight = float(n / (n + self.shrinkage_k))
            shrunk_mean = float(weight * raw_mean + (1.0 - weight) * prior)
            shrunk_rpo = float(shrunk_mean / 20.0)

            self.venue_stats_[(str(fmt), int(vid))] = {
                "match_format": str(fmt),
                "venue_id": int(vid),
                "matches_count": n,
                "raw_mean_runs": raw_mean,
                "raw_std_runs": raw_std,
                "format_prior_mean": prior,
                "shrinkage_weight": weight,
                "shrunk_par_runs": shrunk_mean,
                "shrunk_par_rpo": shrunk_rpo,
            }

        logger.info(
            "Fitted venue par for %d format-venue pairs. Format priors: %s",
            len(self.venue_stats_),
            {k: round(v, 2) for k, v in self.format_priors_.items()},
        )
        return self

    def predict_venue_par(
        self,
        match_format: str,
        venue_id: int,
    ) -> Tuple[float, float]:
        """Predict shrunk venue par runs and RPO for a given format and venue."""
        key = (str(match_format), int(venue_id))
        if key in self.venue_stats_:
            stat = self.venue_stats_[key]
            return stat["shrunk_par_runs"], stat["shrunk_par_rpo"]

        # If venue not seen in this format, fall back to format prior
        prior = self.format_priors_.get(str(match_format), self.global_prior_)
        return prior, float(prior / 20.0)

    def compute_leave_one_out_par(self, matches_df: pd.DataFrame) -> pd.DataFrame:
        """Compute out-of-fold Leave-One-Match-Out (LOO) venue par for every match.

        Guarantees zero data leakage: for every match m at venue v, match m's own
        first-innings score is excluded from the calculation of venue v's benchmark.
        """
        if self.eligible_matches_ is None:
            raise ValueError("Model must be fitted before computing LOO venue par.")

        df = matches_df.copy()
        if "match_format" not in df.columns:
            ipl_cids = {1358, 1715, 2193, 2725, 3298}
            df["match_format"] = df["comp_id"].apply(lambda cid: "T20" if cid in ipl_cids else "T20I")

        # Map of eligible match IDs to their inn1 scores
        elig_sub = self.eligible_matches_.set_index("match_id")
        elig_set = set(elig_sub.index)

        loo_runs: List[float] = []
        loo_rpos: List[float] = []

        for _, row in df.iterrows():
            mid = int(row["match_id"])
            vid = int(row["venue_id"]) if pd.notna(row["venue_id"]) else -1
            fmt = str(row["match_format"])

            key = (fmt, vid)

            # If match was NOT in the eligible training set, full model prediction has no leakage
            if mid not in elig_set:
                runs, rpo = self.predict_venue_par(fmt, vid)
                loo_runs.append(runs)
                loo_rpos.append(rpo)
                continue

            # If match WAS eligible, compute LOO stats by subtracting this match
            match_score = float(elig_sub.loc[mid, "inn1_actual_runs"])
            full_stat = self.venue_stats_.get(key)

            if full_stat is None:
                runs, rpo = self.predict_venue_par(fmt, vid)
                loo_runs.append(runs)
                loo_rpos.append(rpo)
                continue

            n_full = full_stat["matches_count"]
            sum_full = full_stat["raw_mean_runs"] * n_full

            # LOO counts and sums
            n_loo = n_full - 1
            prior_full = self.format_priors_.get(fmt, self.global_prior_)
            n_fmt_full = self.format_counts_.get(fmt, len(self.eligible_matches_))

            # LOO format prior
            sum_fmt_full = prior_full * n_fmt_full
            n_fmt_loo = n_fmt_full - 1
            prior_loo = (sum_fmt_full - match_score) / max(1, n_fmt_loo)

            if n_loo > 0:
                raw_mean_loo = (sum_full - match_score) / n_loo
                weight_loo = n_loo / (n_loo + self.shrinkage_k)
                shrunk_runs = weight_loo * raw_mean_loo + (1.0 - weight_loo) * prior_loo
            else:
                # Only 1 match at this venue in this format: drops to format prior
                shrunk_runs = prior_loo

            shrunk_rpo = shrunk_runs / 20.0
            loo_runs.append(float(shrunk_runs))
            loo_rpos.append(float(shrunk_rpo))

        df["venue_par_runs"] = loo_runs
        df["venue_par_rpo"] = loo_rpos
        return df

    def get_summary_table(self) -> pd.DataFrame:
        """Generate a tidy summary table of all venue par estimates."""
        records = sorted(
            self.venue_stats_.values(),
            key=lambda x: (x["match_format"], -x["matches_count"], x["venue_id"]),
        )
        return pd.DataFrame(records)


def run_venue_par_pipeline(
    matches_path: Path | str = "data/processed/matches_cleaned.csv",
    comps_path: Path | str = "data/raw/competitions.csv",
    match_state_path: Path | str = "data/processed/match_state_features.csv",
    output_summary_path: Path | str = "outputs/pressure/venue_par_summary.csv",
    output_state_path: Path | str = "data/processed/match_state_features.csv",
) -> pd.DataFrame:
    """Orchestrate venue par modeling, LOO attachment, and summary reporting."""
    m_path = Path(matches_path)
    c_path = Path(comps_path)
    st_path = Path(match_state_path)
    out_sum_p = Path(output_summary_path)
    out_st_p = Path(output_state_path)

    out_sum_p.parent.mkdir(parents=True, exist_ok=True)

    matches_df = pd.read_csv(m_path)
    comps_df = pd.read_csv(c_path) if c_path.exists() else None

    # 1. Fit Model
    model = VenueParModel(shrinkage_k=DEFAULT_SHRINKAGE_K)
    model.fit(matches_df, comps_df)

    # 2. Export Summary Table
    summary_df = model.get_summary_table()
    summary_df.to_csv(out_sum_p, index=False)
    logger.info("Exported venue par summary to %s (%d venue-format pairs)", out_sum_p, len(summary_df))

    # 3. Compute LOO Venue Par for Matches
    matches_with_par = model.compute_leave_one_out_par(matches_df)

    # 4. Attach LOO Venue Par to Match-State Features
    if st_path.exists():
        state_df = pd.read_csv(st_path, low_memory=False)
        match_to_par_runs = dict(zip(matches_with_par["match_id"], matches_with_par["venue_par_runs"]))
        match_to_par_rpo = dict(zip(matches_with_par["match_id"], matches_with_par["venue_par_rpo"]))

        state_df["venue_par_runs"] = state_df["match_id"].map(match_to_par_runs)
        state_df["venue_par_rpo"] = state_df["match_id"].map(match_to_par_rpo)
        state_df.to_csv(out_st_p, index=False)
        logger.info("Attached LOO venue par to match state features at %s", out_st_p)
        return state_df

    return matches_with_par


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_venue_par_pipeline()
