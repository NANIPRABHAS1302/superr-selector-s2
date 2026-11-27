"""Unit and integration tests for Phase 2 Canonical Data Cleaning & Reconciliation.

Validates:
1. DLS revised-ball interpretation (preserving legal-ball limits without multiplying by 6).
2. Unresolved DLS matches explicitly flagged without imputation.
3. Legal and illegal delivery classification.
4. Extras accounting, penalty delivery, and legbye anomaly handling.
5. Dismissal normalization, bowler-wicket attribution, and retired hurt classification.
6. Player identity reconciliation and homonym protection.
7. Incomplete match identification and venue-par eligibility partition.
8. Super Over isolation (standard 200,961 vs super over 38 deliveries).
9. Preservation of raw columns and raw input integrity.
10. Deterministic reproducibility of cleaning outputs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.superr_selector.data_cleaning import (
    BOWLER_CREDITED_DISMISSALS,
    ILLEGAL_EXTRAS_TYPES,
    MISSING_SUPER_OVER_MATCH_IDS,
    NOBALL_EXTRAS_TYPES,
    NON_BOWLER_DISMISSALS,
    UNRESOLVED_DLS_MATCH_IDS,
    build_match_exclusion_log,
    build_player_identity_map,
    clean_ball_by_ball,
    clean_matches,
    run_canonical_cleaning,
)

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
OUTPUTS_DIR = Path("outputs/cleaning")

pytestmark = [pytest.mark.requires_raw_data]


@pytest.fixture(scope="module", autouse=True)
def require_raw_data():
    if not (RAW_DIR / "ball_by_ball.csv").exists() or not (RAW_DIR / "matches.csv").exists():
        pytest.skip(
            "Requires original proprietary competition dataset in data/raw/ "
            "(excluded from Git repository due to licensing terms). "
            "Authorized participants: place the 6 raw competition CSVs into data/raw/ to run."
        )


@pytest.fixture(scope="session")
def raw_data():
    """Load raw input data once for test session."""
    if not (RAW_DIR / "matches.csv").exists() or not (RAW_DIR / "ball_by_ball.csv").exists():
        pytest.skip(
            "Requires original proprietary competition dataset in data/raw/ "
            "(excluded from Git repository due to licensing terms). "
            "Authorized participants: place the 6 raw competition CSVs into data/raw/ to run."
        )
    matches = pd.read_csv(RAW_DIR / "matches.csv")
    mapping = pd.read_csv(RAW_DIR / "competition_team_player_mapping.csv")
    pxi = pd.read_csv(RAW_DIR / "playing_eleven.csv")
    bbb = pd.read_csv(RAW_DIR / "ball_by_ball.csv", low_memory=False)
    return {
        "matches": matches,
        "mapping": mapping,
        "pxi": pxi,
        "bbb": bbb,
    }


@pytest.fixture(scope="session")
def processed_data(raw_data):
    """Load or generate processed datasets."""
    # Ensure generated files exist
    if not (PROCESSED_DIR / "ball_by_ball_cleaned.csv").exists():
        run_canonical_cleaning()

    clean_bbb = pd.read_csv(PROCESSED_DIR / "ball_by_ball_cleaned.csv", low_memory=False)
    so_bbb = pd.read_csv(PROCESSED_DIR / "super_over_deliveries.csv", low_memory=False)
    clean_matches_df = pd.read_csv(PROCESSED_DIR / "matches_cleaned.csv")
    player_map = pd.read_csv(PROCESSED_DIR / "player_identity_map.csv")
    exclusion_log = pd.read_csv(PROCESSED_DIR / "match_exclusion_log.csv")

    with open(OUTPUTS_DIR / "cleaning_summary.json", encoding="utf-8") as f:
        summary = json.load(f)

    return {
        "clean_bbb": clean_bbb,
        "so_bbb": so_bbb,
        "clean_matches": clean_matches_df,
        "player_map": player_map,
        "exclusion_log": exclusion_log,
        "summary": summary,
    }


def test_dls_revised_ball_interpretation(raw_data, processed_data):
    """Verify revised overs are legal balls and never multiplied by 6."""
    clean_m = processed_data["clean_matches"]

    # Check non-null revised overs values in matches
    rev1 = clean_m[clean_m["first_inn_revised_overs"].notna()]
    for _, r in rev1.iterrows():
        # Values must match first_inn_revised_overs directly as ball limits
        assert r["first_inn_max_legal_balls"] == int(r["first_inn_revised_overs"])
        # Values are multiples of 6 (overs * 6) between 30 and 114
        assert int(r["first_inn_revised_overs"]) % 6 == 0
        assert 30 <= int(r["first_inn_revised_overs"]) <= 114

    rev2 = clean_m[clean_m["second_inn_revised_overs"].notna()]
    for _, r in rev2.iterrows():
        assert r["second_inn_max_legal_balls"] == int(r["second_inn_revised_overs"])
        assert int(r["second_inn_revised_overs"]) % 6 == 0
        assert 30 <= int(r["second_inn_revised_overs"]) <= 114

    # Standard unshortened matches must have max legal balls = 120
    standard_m = clean_m[clean_m["first_inn_revised_overs"].isna()]
    assert (standard_m["first_inn_max_legal_balls"] == 120).all()


def test_unresolved_dls_matches_explicitly_flagged(processed_data):
    """Verify 4 DLS matches with missing metadata are flagged and not imputed."""
    clean_m = processed_data["clean_matches"]

    unresolved = clean_m[clean_m["is_dls_unresolved"] == True]
    assert set(unresolved["match_id"]) == UNRESOLVED_DLS_MATCH_IDS
    assert len(unresolved) == 4

    # Confirm metadata fields are NaN / None without invention
    for _, r in unresolved.iterrows():
        assert pd.isna(r["revised_target"])
        assert pd.isna(r["first_inn_revised_overs"])
        assert pd.isna(r["second_inn_revised_overs"])
        assert pd.isna(r["second_inn_max_legal_balls"])
        assert r["is_dls"] == True


def test_legal_and_illegal_delivery_classification(raw_data, processed_data):
    """Verify delivery classification: 192,445 legal, 8,554 illegal, 193,285 batter balls."""
    clean_bbb = processed_data["clean_bbb"]
    so_bbb = processed_data["so_bbb"]

    total_deliveries = len(clean_bbb) + len(so_bbb)
    assert total_deliveries == 200999

    total_legal = int(clean_bbb["is_legal_delivery"].sum()) + int(so_bbb["is_legal_delivery"].sum())
    total_illegal = int((~clean_bbb["is_legal_delivery"]).sum()) + int((~so_bbb["is_legal_delivery"]).sum())
    total_batter_balls = int(clean_bbb["is_batter_ball"].sum()) + int(so_bbb["is_batter_ball"].sum())

    assert total_legal == 192445
    assert total_illegal == 8554
    assert total_legal + total_illegal == 200999
    assert total_batter_balls == 193285  # 200,999 - 7,714 wides


def test_extras_accounting_and_anomalies(processed_data):
    """Verify extras normalization, penalty delivery, and legbye anomaly handling."""
    clean_bbb = processed_data["clean_bbb"]

    # 1. Penalty delivery at match 16753, innings 2, over 6, ball 4
    penalty_row = clean_bbb[
        (clean_bbb["match_id"] == 16753)
        & (clean_bbb["innings"] == 2)
        & (clean_bbb["overid"] == 6)
        & (clean_bbb["over_ball_num"] == 4)
    ].iloc[0]

    assert penalty_row["extras_type"] == "Penalty"
    assert penalty_row["norm_extras_type"] == "penalty"
    assert penalty_row["extras1_runs"] == 5
    assert penalty_row["total_extras_runs"] == 5
    assert penalty_row["is_legal_delivery"] == True
    assert penalty_row["is_batter_ball"] == True

    # 2. Legbye anomaly at match 37099, innings 1, over 14, ball 1
    # raw runs was 1, raw extras1_runs was 0, extras_type was 'legbyes'
    legbye_row = clean_bbb[
        (clean_bbb["match_id"] == 37099)
        & (clean_bbb["innings"] == 1)
        & (clean_bbb["overid"] == 14)
        & (clean_bbb["over_ball_num"] == 1)
    ].iloc[0]

    assert legbye_row["extras_type"] == "legbyes"
    assert legbye_row["runs"] == 1  # raw preserved
    assert legbye_row["extras1_runs"] == 0  # raw preserved
    assert legbye_row["batter_runs_awarded"] == 0  # normalized
    assert legbye_row["total_extras_runs"] == 1  # normalized
    assert legbye_row["total_delivery_runs"] == 1

    # 3. Deliveries without extras
    no_extras = clean_bbb[clean_bbb["norm_extras_type"].isna()]
    assert len(no_extras) == len(clean_bbb[clean_bbb["extras_type"].isna()])


def test_dismissal_and_bowler_wicket_attribution(processed_data):
    """Verify dismissal normalization and bowler-wicket attribution."""
    clean_bbb = processed_data["clean_bbb"]
    so_bbb = processed_data["so_bbb"]

    comb_bbb = pd.concat([clean_bbb, so_bbb], ignore_index=True)

    # 10,881 total wickets in raw
    assert comb_bbb["is_wicket"].sum() == 10881

    # Bowler-credited wickets: 10,272
    bowler_wkts = comb_bbb[comb_bbb["is_bowler_wicket"] == True]
    assert len(bowler_wkts) == 10272
    assert set(bowler_wkts["norm_dismissal_type"].unique()).issubset(BOWLER_CREDITED_DISMISSALS)

    # Non-bowler wickets: 609 (600 RunOut, 6 Retire Out, 3 Obstructing the field)
    non_bowler_wkts = comb_bbb[(comb_bbb["is_wicket"] == True) & (~comb_bbb["is_bowler_wicket"])]
    assert len(non_bowler_wkts) == 609
    assert set(non_bowler_wkts["norm_dismissal_type"].unique()) == {"run out", "retired out", "obstructing the field"}

    # Retired hurt: 12 events where is_wicket=False
    ret_hurt = comb_bbb[comb_bbb["is_retired_hurt"] == True]
    assert len(ret_hurt) == 12
    assert (ret_hurt["is_wicket"] == False).all()
    assert (ret_hurt["norm_dismissal_type"] == "retired hurt").all()
    assert ret_hurt["dismissed_player_id"].notna().all()

    # Retire Out missing dismissed_player_id resolution (match 40709, inn 2, over 19.5 -> 7897 Tilak Varma)
    tilak_retire = comb_bbb[
        (comb_bbb["match_id"] == 40709)
        & (comb_bbb["innings"] == 2)
        & (comb_bbb["overid"] == 19)
        & (comb_bbb["over_ball_num"] == 5)
    ].iloc[0]
    assert pd.isna(tilak_retire["dismissed_player_id"])  # raw preserved
    assert tilak_retire["canonical_dismissed_player_id"] == 7897  # resolved
    assert tilak_retire["canonical_dismissed_player_name"] == "Namboori Tilak Varma"


def test_player_id_reconciliation_and_homonym_protection(processed_data):
    """Verify player identity mapping, merges, and homonym protection."""
    pmap = processed_data["player_map"]

    assert len(pmap) == 1217
    assert pmap["source_player_id"].nunique() == 1217
    assert pmap["canonical_player_id"].nunique() == 1212

    # Check 5 verified merges
    merges = pmap[pmap["decision"] == "MERGED"].set_index("source_player_id")
    assert len(merges) == 5

    assert merges.loc[39444, "canonical_player_id"] == 8638  # Basil Hameed
    assert merges.loc[36153, "canonical_player_id"] == 8729  # Haider Shah
    assert merges.loc[28978, "canonical_player_id"] == 27373  # Muhammad Farooq
    assert merges.loc[39479, "canonical_player_id"] == 29833  # Bashir Ahmad
    assert merges.loc[3083, "canonical_player_id"] == 20229  # Mohammad Ali

    # Check homonym protection (distinct IDs must NOT be merged)
    homonyms = pmap[pmap["decision"] == "HOMONYM_PRESERVED"].set_index("source_player_id")
    assert len(homonyms) == 6

    # Abdul Samad: 7446 (IND) and 6922 (PAK)
    assert homonyms.loc[7446, "canonical_player_id"] == 7446
    assert homonyms.loc[6922, "canonical_player_id"] == 6922
    assert homonyms.loc[7446, "canonical_player_id"] != homonyms.loc[6922, "canonical_player_id"]

    # Rashid Khan: 4722 (AFG) and 20172 (NEP)
    assert homonyms.loc[4722, "canonical_player_id"] == 4722
    assert homonyms.loc[20172, "canonical_player_id"] == 20172
    assert homonyms.loc[4722, "canonical_player_id"] != homonyms.loc[20172, "canonical_player_id"]

    # Haider Ali: 7338 (PAK) and 28756 (UAE)
    assert homonyms.loc[7338, "canonical_player_id"] == 7338
    assert homonyms.loc[28756, "canonical_player_id"] == 28756
    assert homonyms.loc[7338, "canonical_player_id"] != homonyms.loc[28756, "canonical_player_id"]

    # Name standardization: 4458 -> Aneurin Donald
    std_name = pmap[pmap["source_player_id"] == 4458].iloc[0]
    assert std_name["decision"] == "STANDARDIZED_NAME"
    assert std_name["canonical_player_name"] == "Aneurin Donald"


def test_incomplete_match_and_venue_par_filtering(processed_data):
    """Verify abandoned, no-result, and venue-par eligibility classification."""
    clean_m = processed_data["clean_matches"]

    # Abandoned matches: 19
    aband = clean_m[clean_m["is_abandoned"] == True]
    assert len(aband) == 19

    # No Result matches: 21
    nr = clean_m[clean_m["is_no_result"] == True]
    assert len(nr) == 21

    # Completed matches: 843
    comp = clean_m[clean_m["is_completed_match"] == True]
    assert len(comp) == 843
    assert len(aband) + len(nr) + len(comp) == 883

    # Venue par eligibility: 820 eligible, 63 excluded
    eligible = clean_m[clean_m["is_venue_par_eligible"] == True]
    excluded = clean_m[clean_m["is_venue_par_eligible"] == False]
    assert len(eligible) == 820
    assert len(excluded) == 63
    assert len(eligible) + len(excluded) == 883

    # All abandoned and no-result matches must be excluded from venue par
    assert (aband["is_venue_par_eligible"] == False).all()
    assert (nr["is_venue_par_eligible"] == False).all()

    # All rain-shortened Inn1 matches must be excluded from venue par
    shortened_inn1 = clean_m[clean_m["first_inn_revised_overs"].notna()]
    assert (shortened_inn1["is_venue_par_eligible"] == False).all()


def test_super_over_exclusion_and_isolation(processed_data):
    """Verify complete isolation of Super Overs from standard ball_by_ball_cleaned.csv."""
    clean_bbb = processed_data["clean_bbb"]
    so_bbb = processed_data["so_bbb"]

    # Standard dataset must ONLY have innings 1 and 2
    assert set(clean_bbb["innings"].unique()) == {1, 2}
    assert (clean_bbb["is_super_over"] == False).all()
    assert len(clean_bbb) == 200961

    # Super over dataset must ONLY have innings >= 3
    assert (so_bbb["innings"] >= 3).all()
    assert (so_bbb["is_super_over"] == True).all()
    assert len(so_bbb) == 38

    # Sum must equal exact raw row count
    assert len(clean_bbb) + len(so_bbb) == 200999


def test_preservation_of_raw_input_columns(raw_data, processed_data):
    """Verify all 33 original raw columns are preserved in ball_by_ball_cleaned."""
    raw_bbb = raw_data["bbb"]
    clean_bbb = processed_data["clean_bbb"]

    # All 33 raw column names must exist in clean_bbb
    for col in raw_bbb.columns:
        assert col in clean_bbb.columns, f"Raw column {col} missing in clean_bbb"

    # Data in raw columns must match exactly
    sample_cols = ["match_id", "innings", "overid", "over_ball_num", "runs", "is_wicket", "extras_type"]
    sample_raw = raw_bbb[raw_bbb["innings"] <= 2][sample_cols].reset_index(drop=True)
    sample_clean = clean_bbb[sample_cols].reset_index(drop=True)

    # Compare values
    pd.testing.assert_series_equal(sample_raw["match_id"], sample_clean["match_id"])
    pd.testing.assert_series_equal(sample_raw["runs"], sample_clean["runs"])
    pd.testing.assert_series_equal(sample_raw["is_wicket"], sample_clean["is_wicket"])


def test_exclusion_log_integrity(processed_data):
    """Verify match exclusion log captures all required categories."""
    excl = processed_data["exclusion_log"]

    categories = set(excl["category"].unique())
    assert "ABANDONED" in categories
    assert "NO_RESULT" in categories
    assert "RAIN_SHORTENED_INN1" in categories
    assert "UNRESOLVED_DLS" in categories
    assert "SUPER_OVER_MISSING_BALLS" in categories

    # Verify 4 unresolved DLS matches in log
    unresolved_dls = excl[excl["category"] == "UNRESOLVED_DLS"]
    assert set(unresolved_dls["match_id"]) == UNRESOLVED_DLS_MATCH_IDS

    # Verify 3 missing super over delivery matches in log
    missing_so = excl[excl["category"] == "SUPER_OVER_MISSING_BALLS"]
    assert set(missing_so["match_id"]) == MISSING_SUPER_OVER_MATCH_IDS


def test_reproducibility_of_cleaning_outputs(tmp_path):
    """Verify pipeline reproducibility by running cleaning in temporary directory."""
    if not (RAW_DIR / "matches.csv").exists() or not (RAW_DIR / "ball_by_ball.csv").exists():
        pytest.skip(
            "Requires original proprietary competition dataset in data/raw/ "
            "(excluded from Git repository due to licensing terms). "
            "Authorized participants: place the 6 raw competition CSVs into data/raw/ to run."
        )
    out_summary = run_canonical_cleaning(
        raw_dir=RAW_DIR,
        processed_dir=tmp_path / "processed",
        outputs_dir=tmp_path / "outputs",
        docs_dir=tmp_path / "docs",
    )

    # Check identical metrics
    assert out_summary["raw_counts"]["deliveries"] == 200999
    assert out_summary["cleaned_counts"]["standard_deliveries"] == 200961
    assert out_summary["cleaned_counts"]["super_over_deliveries"] == 38
    assert out_summary["cleaned_counts"]["canonical_players"] == 1212
    assert out_summary["cleaned_counts"]["venue_par_eligible_matches"] == 820
    assert out_summary["checks_summary"]["passed"] == 9
    assert out_summary["checks_summary"]["failed"] == 0
