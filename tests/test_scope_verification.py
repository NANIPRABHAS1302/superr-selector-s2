"""Unit and integration tests for Phase 2.1 Analytical Scope Verification.

Validates:
1. Official competition filtering (IPL + T20I vs Developmental).
2. Exact reference count parity across all delivery partitions.
3. Venue-par eligibility breakdown (820 eligible = 358 IPL + 432 T20I + 30 Developmental; 63 excluded).
4. Legal-ball accounting in venue-par matches (739 at 120 balls, 79 bowled out, 2 IPL short-overs).
5. Player merge verification and homonym integrity in official scope.
6. Complete delivery accounting and deduplication in official dataset (zero duplicate deliveries).
7. Parity between competition scope summary and canonical datasets.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.superr_selector.data_cleaning import (
    DEVELOPMENTAL_COMP_IDS,
    IPL_COMP_IDS,
    UNRESOLVED_DLS_MATCH_IDS,
)

PROCESSED_DIR = Path("data/processed")
OUTPUTS_DIR = Path("outputs/cleaning")
RAW_DIR = Path("data/raw")

pytestmark = [pytest.mark.requires_processed_data]


@pytest.fixture(scope="session")
def scope_data():
    """Load canonical and scoped datasets."""
    off_path = PROCESSED_DIR / "official_ipl_t20i_deliveries.csv"
    if not off_path.exists():
        pytest.skip(
            "Requires intermediate processed dataset 'data/processed/official_ipl_t20i_deliveries.csv' "
            "(excluded from Git repository due to file size). "
            "To generate, run the Phase 2 scope verification pipeline with authorized raw competition data."
        )
    off_std = pd.read_csv(off_path, low_memory=False)
    dev_all = pd.read_csv(PROCESSED_DIR / "developmental_deliveries.csv", low_memory=False)
    off_so = pd.read_csv(PROCESSED_DIR / "official_super_over_deliveries.csv", low_memory=False)
    all_std = pd.read_csv(PROCESSED_DIR / "ball_by_ball_cleaned.csv", low_memory=False)
    all_so = pd.read_csv(PROCESSED_DIR / "super_over_deliveries.csv", low_memory=False)
    matches = pd.read_csv(PROCESSED_DIR / "matches_cleaned.csv")
    comps = pd.read_csv(RAW_DIR / "competitions.csv")
    pmap = pd.read_csv(PROCESSED_DIR / "player_identity_map.csv")
    scope_summary = pd.read_csv(PROCESSED_DIR / "competition_scope_summary.csv")

    return {
        "off_std": off_std,
        "dev_all": dev_all,
        "off_so": off_so,
        "all_std": all_std,
        "all_so": all_so,
        "matches": matches,
        "comps": comps,
        "pmap": pmap,
        "scope_summary": scope_summary,
    }


def test_official_competition_scope_deliveries_counts(scope_data):
    """Verify exact delivery counts matching Phase 2.1 audited reference numbers."""
    off_std = scope_data["off_std"]
    dev_all = scope_data["dev_all"]
    off_so = scope_data["off_so"]
    all_std = scope_data["all_std"]
    all_so = scope_data["all_so"]

    # 1. Official IPL + T20I standard-innings deliveries: 193,988
    assert len(off_std) == 193988

    # 2. Official Super Over deliveries: 26
    assert len(off_so) == 26

    # 3. Official IPL + T20I deliveries before Super Over exclusion: 194,014
    assert len(off_std) + len(off_so) == 194014

    # 4. Developmental-competition deliveries: 6,985 (6,973 std + 12 super over)
    assert len(dev_all) == 6985
    dev_std = dev_all[dev_all["is_super_over"] == False]
    dev_so = dev_all[dev_all["is_super_over"] == True]
    assert len(dev_std) == 6973
    assert len(dev_so) == 12

    # 5. All standard-innings deliveries: 200,961
    assert len(all_std) == 200961
    assert len(off_std) + len(dev_std) == 200961

    # 6. All Super Over deliveries: 38
    assert len(all_so) == 38
    assert len(off_so) + len(dev_so) == 38

    # 7. Total raw deliveries: 200,999
    assert len(off_std) + len(off_so) + len(dev_all) == 200999


def test_competition_scope_partition(scope_data):
    """Verify partition of competitions and matches across IPL, T20I, and Developmental."""
    comps = scope_data["comps"]
    matches = scope_data["matches"]

    # Competitions: 141 total (5 IPL, 134 T20I, 2 Developmental)
    assert len(comps) == 141
    ipl_comps = comps[comps["comp_id"].isin(IPL_COMP_IDS)]
    dev_comps = comps[comps["comp_id"].isin(DEVELOPMENTAL_COMP_IDS)]
    t20i_comps = comps[comps["match_format"] == "T20I"]

    assert len(ipl_comps) == 5
    assert len(dev_comps) == 2
    assert len(t20i_comps) == 134
    assert len(ipl_comps) + len(dev_comps) + len(t20i_comps) == 141

    # Matches: 883 total (371 IPL, 482 T20I, 30 Developmental)
    assert len(matches) == 883
    ipl_matches = matches[matches["comp_id"].isin(IPL_COMP_IDS)]
    dev_matches = matches[matches["comp_id"].isin(DEVELOPMENTAL_COMP_IDS)]
    t20i_matches = matches[matches["comp_id"].isin(t20i_comps["comp_id"])]

    assert len(ipl_matches) == 371
    assert len(dev_matches) == 30
    assert len(t20i_matches) == 482
    assert len(ipl_matches) + len(dev_matches) + len(t20i_matches) == 883

    # Venue-Par Eligible Matches: 820 total (358 IPL, 432 T20I, 30 Developmental)
    assert matches["is_venue_par_eligible"].sum() == 820
    assert ipl_matches["is_venue_par_eligible"].sum() == 358
    assert t20i_matches["is_venue_par_eligible"].sum() == 432
    assert dev_matches["is_venue_par_eligible"].sum() == 30
    assert 358 + 432 + 30 == 820

    # Venue-Par Excluded Matches: 63 total (13 IPL, 50 T20I, 0 Developmental)
    assert (~matches["is_venue_par_eligible"]).sum() == 63
    assert (~ipl_matches["is_venue_par_eligible"]).sum() == 13
    assert (~t20i_matches["is_venue_par_eligible"]).sum() == 50
    assert (~dev_matches["is_venue_par_eligible"]).sum() == 0
    assert 13 + 50 + 0 == 63


def test_venue_par_legal_deliveries_accounting(scope_data):
    """Verify actual legal ball distribution and short-over handling in eligible matches."""
    matches = scope_data["matches"]
    eligible = matches[matches["is_venue_par_eligible"] == True]

    assert len(eligible) == 820

    # 739 matches had exactly 120 legal balls in Innings 1
    full_120 = eligible[eligible["inn1_actual_legal_balls"] == 120]
    assert len(full_120) == 739

    # 81 matches had <= 119 legal balls in Innings 1
    sub_119 = eligible[eligible["inn1_actual_legal_balls"] <= 119]
    assert len(sub_119) == 81

    # 79 of these 81 matches were completed because the team was bowled out (10 wickets)
    bowled_out = sub_119[sub_119["inn1_actual_wickets"] == 10]
    assert len(bowled_out) == 79

    # Exactly 2 matches were IPL matches with 5-ball Over 14 (overs 1-20 bowled, 119 balls, <10 wkts)
    short_overs = sub_119[sub_119["inn1_actual_wickets"] < 10]
    assert len(short_overs) == 2
    assert set(short_overs["match_id"]) == {14130, 14164}
    for _, r in short_overs.iterrows():
        assert r["inn1_actual_legal_balls"] == 119
        assert r["comp_id"] == 1358  # IPL 2022


def test_player_identity_merges_in_official_scope(scope_data):
    """Verify the 5 player ID merges and confirm no ambiguity in official scope."""
    pmap = scope_data["pmap"]
    off_std = scope_data["off_std"]

    merges = pmap[pmap["decision"] == "MERGED"].set_index("source_player_id")
    assert len(merges) == 5

    # 1. Basil Hameed: 39444 -> 8638
    assert merges.loc[39444, "canonical_player_id"] == 8638
    # 2. Haider Shah: 36153 -> 8729
    assert merges.loc[36153, "canonical_player_id"] == 8729
    # 3. Muhammad Farooq: 28978 -> 27373
    assert merges.loc[28978, "canonical_player_id"] == 27373
    # 4. Bashir Ahmad: 39479 -> 29833
    assert merges.loc[39479, "canonical_player_id"] == 29833
    # 5. Mohammad Ali: 3083 -> 20229
    assert merges.loc[3083, "canonical_player_id"] == 20229

    # Confirm raw IDs 39444 and 36153 DO NOT appear in official IPL/T20I deliveries
    # (they only appeared in developmental comp 2670)
    assert not (off_std["striker_id"] == 39444).any()
    assert not (off_std["bowler_id"] == 39444).any()
    assert not (off_std["striker_id"] == 36153).any()
    assert not (off_std["bowler_id"] == 36153).any()

    # Confirm homonym protections: IDs remain distinct
    assert pmap.loc[pmap["source_player_id"] == 7446, "canonical_player_id"].values[0] == 7446
    assert pmap.loc[pmap["source_player_id"] == 6922, "canonical_player_id"].values[0] == 6922
    assert pmap.loc[pmap["source_player_id"] == 4722, "canonical_player_id"].values[0] == 4722
    assert pmap.loc[pmap["source_player_id"] == 20172, "canonical_player_id"].values[0] == 20172
    assert pmap.loc[pmap["source_player_id"] == 7338, "canonical_player_id"].values[0] == 7338
    assert pmap.loc[pmap["source_player_id"] == 28756, "canonical_player_id"].values[0] == 28756


def test_delivery_accounting_and_deduplication(scope_data):
    """Verify delivery arithmetic, legality, wickets, and zero duplicates in official dataset."""
    off_std = scope_data["off_std"]

    assert len(off_std) == 193988

    # 1. Total runs == batter_runs_awarded + total_extras_runs for every delivery
    runs_consistent = (off_std["total_delivery_runs"] == (off_std["batter_runs_awarded"] + off_std["total_extras_runs"])).all()
    assert runs_consistent

    # 2. Legality partition: 185,692 legal + 8,296 illegal = 193,988
    legal_cnt = off_std["is_legal_delivery"].sum()
    illegal_cnt = (~off_std["is_legal_delivery"]).sum()
    assert legal_cnt == 185692
    assert illegal_cnt == 8296
    assert legal_cnt + illegal_cnt == 193988

    # 3. Wickets partition: 10,478 total = 9,899 bowler wickets + 579 non-bowler dismissals
    total_wkts = off_std["is_wicket"].sum()
    bowler_wkts = off_std["is_bowler_wicket"].sum()
    run_outs = (off_std["norm_dismissal_type"] == "run out").sum()
    retire_outs = (off_std["norm_dismissal_type"] == "retired out").sum()
    obs_field = (off_std["norm_dismissal_type"] == "obstructing the field").sum()

    assert total_wkts == 10478
    assert bowler_wkts == 9899
    assert run_outs == 571
    assert retire_outs == 6
    assert obs_field == 2
    assert bowler_wkts + run_outs + retire_outs + obs_field == total_wkts

    # 4. Retired Hurt: 11 events in official scope with is_wicket=False
    ret_hurt = off_std[off_std["is_retired_hurt"] == True]
    assert len(ret_hurt) == 11
    assert (ret_hurt["is_wicket"] == False).all()

    # 5. ZERO duplicate deliveries across delivery coordinates
    dup_cols = ["match_id", "innings", "overid", "over_ball_num", "innings_ball_num"]
    assert off_std.duplicated(subset=dup_cols).sum() == 0


def test_competition_scope_summary_consistency(scope_data):
    """Verify consistency between competition_scope_summary.csv and canonical datasets."""
    summary = scope_data["scope_summary"]
    off_std = scope_data["off_std"]
    off_so = scope_data["off_so"]
    dev_all = scope_data["dev_all"]

    assert len(summary) == 141

    # Aggregate checks
    agg = summary.groupby("scope_category").sum(numeric_only=True)

    # IPL
    assert agg.loc["OFFICIAL_IPL", "total_matches"] == 371
    assert agg.loc["OFFICIAL_IPL", "venue_par_eligible_matches"] == 358
    assert agg.loc["OFFICIAL_IPL", "venue_par_excluded_matches"] == 13
    assert agg.loc["OFFICIAL_IPL", "standard_deliveries"] == 87673
    assert agg.loc["OFFICIAL_IPL", "super_over_deliveries"] == 14
    assert agg.loc["OFFICIAL_IPL", "total_deliveries"] == 87687

    # T20I
    assert agg.loc["OFFICIAL_T20I", "total_matches"] == 482
    assert agg.loc["OFFICIAL_T20I", "venue_par_eligible_matches"] == 432
    assert agg.loc["OFFICIAL_T20I", "venue_par_excluded_matches"] == 50
    assert agg.loc["OFFICIAL_T20I", "standard_deliveries"] == 106315
    assert agg.loc["OFFICIAL_T20I", "super_over_deliveries"] == 12
    assert agg.loc["OFFICIAL_T20I", "total_deliveries"] == 106327

    # Developmental
    assert agg.loc["DEVELOPMENTAL", "total_matches"] == 30
    assert agg.loc["DEVELOPMENTAL", "venue_par_eligible_matches"] == 30
    assert agg.loc["DEVELOPMENTAL", "venue_par_excluded_matches"] == 0
    assert agg.loc["DEVELOPMENTAL", "standard_deliveries"] == 6973
    assert agg.loc["DEVELOPMENTAL", "super_over_deliveries"] == 12
    assert agg.loc["DEVELOPMENTAL", "total_deliveries"] == 6985

    # Total Sums
    assert summary["total_matches"].sum() == 883
    assert summary["venue_par_eligible_matches"].sum() == 820
    assert summary["venue_par_excluded_matches"].sum() == 63
    assert summary["standard_deliveries"].sum() == 200961
    assert summary["super_over_deliveries"].sum() == 38
    assert summary["total_deliveries"].sum() == 200999
