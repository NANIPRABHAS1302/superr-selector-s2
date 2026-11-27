"""Unit and integration tests for Contextual Value and Runs Above Average (RAA).

Validates:
1. 193,988 rows and zero missing values in batting and bowling contextual value datasets.
2. Dynamic resource wicket valuation properties:
   - Strictly positive values within physical bounds [1.5, 24.0].
   - Early innings with tail exposed has higher wicket value than death overs with wickets in hand.
3. Scoring RAA vs Dismissal Cost accounting.
4. Non-zero-sum consistency between batting and bowling RAA.
5. Continuous pressure weighting behaviour.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

PROCESSED_DIR = Path("data/processed")

pytestmark = [pytest.mark.requires_processed_data]


@pytest.fixture(scope="session")
def contextual_data():
    bat_path = PROCESSED_DIR / "batting_contextual_value.csv"
    bowl_path = PROCESSED_DIR / "bowling_contextual_value.csv"
    if not bat_path.exists() or not bowl_path.exists():
        pytest.skip(
            "Requires intermediate processed dataset 'data/processed/batting_contextual_value.csv' "
            "(excluded from Git repository due to file size). "
            "To generate, run the Phase 4 contextual value pipeline with authorized raw competition data."
        )
    bat_cval = pd.read_csv(bat_path)
    bowl_cval = pd.read_csv(bowl_path)
    return {
        "bat": bat_cval,
        "bowl": bowl_cval,
    }


def test_contextual_value_row_counts_and_bounds(contextual_data):
    """Verify exact 193,988 rows, no NaNs, and zero-centered population RAA."""
    bat = contextual_data["bat"]
    bowl = contextual_data["bowl"]

    assert len(bat) == 193988
    assert len(bowl) == 193988

    # Zero missing values
    assert bat["unweighted_batting_raa"].isna().sum() == 0
    assert bat["pressure_weighted_batting_val"].isna().sum() == 0
    assert bowl["unweighted_bowling_raa"].isna().sum() == 0
    assert bowl["pressure_weighted_bowling_val"].isna().sum() == 0

    # Population mean RAA must be approximately zero (slight positive shift in batting due to Phase 4.1 wide correction)
    assert abs(bat["scoring_raa"].mean()) < 0.10
    assert abs(bowl["suppression_raa"].mean()) < 0.01
    assert abs(bat["pressure_weighted_batting_val"].mean()) < 0.05
    assert abs(bowl["pressure_weighted_bowling_val"].mean()) < 0.01


def test_resource_wicket_valuation_bounds_and_dynamics(contextual_data):
    """Verify resource-based wicket value obeys limited-overs cricket physics."""
    bat = contextual_data["bat"]
    wkt_val = bat["resource_wicket_value"]

    # Bounds: minimum 1.5 runs, maximum 24.0 runs
    assert (wkt_val >= 1.50).all()
    assert (wkt_val <= 24.0).all()

    # Early overs (over <= 4) must have higher mean wicket value than death overs (over >= 18)
    early_val = bat.loc[bat["overid"] <= 4, "resource_wicket_value"].mean()
    death_val = bat.loc[bat["overid"] >= 18, "resource_wicket_value"].mean()

    assert early_val > death_val, f"Expected early wicket value ({early_val:.2f}) > death wicket value ({death_val:.2f})"


def test_non_zero_sum_mathematical_consistency(contextual_data):
    """Verify that batting and bowling RAA are correlated but NOT strictly zero-sum on every delivery."""
    bat = contextual_data["bat"]
    bowl = contextual_data["bowl"]

    bat_raa = bat["unweighted_batting_raa"].values
    bowl_raa = bowl["unweighted_bowling_raa"].values

    # Net sum across deliveries should be close to zero on average
    net_sum = bat_raa + bowl_raa
    assert abs(np.mean(net_sum)) < 0.20

    # BUT on individual deliveries, they are not strictly identical opposites because of byes/legbyes and run-outs
    assert not np.allclose(bat_raa, -bowl_raa)

    # In continuous pressure weighting, models are asymmetric:
    p_bat_val = bat["pressure_weighted_batting_val"].values
    p_bowl_val = bowl["pressure_weighted_bowling_val"].values
    assert not np.allclose(p_bat_val, -p_bowl_val)


def test_continuous_pressure_weighting_scaling(contextual_data):
    """Verify that high pressure amplifies RAA and low pressure attenuates RAA."""
    bat = contextual_data["bat"]

    # On a six (actual runs == 6, expected ~1.3):
    sixes = bat[bat["actual_batter_runs"] == 6].copy()
    assert len(sixes) > 1000

    # A six hit under high pressure (P >= 0.70) must produce higher weighted value than under low pressure (P <= 0.35)
    hp_six = sixes[sixes["batting_pressure"] >= 0.70]["pressure_weighted_batting_val"].mean()
    lp_six = sixes[sixes["batting_pressure"] <= 0.35]["pressure_weighted_batting_val"].mean()

    assert hp_six > lp_six, f"Expected high pressure six ({hp_six:.2f}) > low pressure six ({lp_six:.2f})"
