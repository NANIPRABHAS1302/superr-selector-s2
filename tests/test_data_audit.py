"""Pytest suite for Phase 1 SupeRR Selector Season 2 data-quality audit."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.superr_selector.data_audit import (
    RAW_DATASETS,
    build_dataset_inventory,
    build_schema_summary,
    run_data_quality_checks,
)

RAW_DIR = Path("data/raw")
DATA_PACK_DIR = Path("Data Pack")
OUTPUTS_DIR = Path("outputs")
AUDIT_DIR = Path("outputs/audit")
DOCS_DIR = Path("docs/data_audit")

pytestmark = [pytest.mark.requires_raw_data]


@pytest.fixture(scope="module", autouse=True)
def require_raw_data():
    if not (RAW_DIR / "ball_by_ball.csv").exists():
        pytest.skip(
            "Requires original proprietary competition dataset in data/raw/ "
            "(excluded from Git repository due to licensing terms). "
            "Authorized participants: place the 6 raw competition CSVs into data/raw/ to run."
        )


@pytest.fixture(scope="module")
def inventory() -> dict:
    return build_dataset_inventory(raw_dir=RAW_DIR, data_pack_dir=DATA_PACK_DIR)


@pytest.fixture(scope="module")
def schema() -> dict:
    return build_schema_summary(raw_dir=RAW_DIR)


@pytest.fixture(scope="module")
def quality_result() -> tuple[list[dict], dict]:
    return run_data_quality_checks(
        raw_dir=RAW_DIR, outputs_dir=OUTPUTS_DIR, data_pack_dir=DATA_PACK_DIR
    )


def test_1_row_and_column_counts_and_datapack_parity(inventory: dict) -> None:
    expected = {
        "competitions.csv": (141, 4),
        "teams.csv": (353, 3),
        "matches.csv": (883, 22),
        "playing_eleven.csv": (28381, 9),
        "competition_team_player_mapping.csv": (6413, 6),
        "ball_by_ball.csv": (200999, 33),
    }
    assert inventory["total_files"] == 6
    assert inventory["all_match_data_pack_sha256"] is True
    for fname in RAW_DATASETS:
        ds = inventory["datasets"][fname]
        assert (ds["rows"], ds["columns"]) == expected[fname]
        assert ds["matches_data_pack"] is True


def test_2_match_id_consistency(quality_result: tuple[list[dict], dict]) -> None:
    checks, details = quality_result
    chk_orphan = next(c for c in checks if c["check_id"] == "CHK-02A")
    assert chk_orphan["status"] == "VERIFIED"
    assert chk_orphan["discrepancy_count"] == 0
    assert len(details["missing_bbb_matches"]) == 16
    assert details["missing_pxi_matches"] == [36210, 41503, 48513]


def test_3_competition_id_consistency(quality_result: tuple[list[dict], dict]) -> None:
    checks, details = quality_result
    chk_orphan = next(c for c in checks if c["check_id"] == "CHK-03A")
    assert chk_orphan["status"] == "VERIFIED"
    assert details["comps_no_matches"] == [2940, 3405, 3473]
    assert details["comps_no_map"] == [2940]
    assert (1537, 23) in details["extra_ct_teams"]
    assert (1537, 27) in details["extra_ct_teams"]


def test_4_player_id_consistency(quality_result: tuple[list[dict], dict]) -> None:
    checks, details = quality_result
    chk_ref = next(c for c in checks if c["check_id"] == "CHK-04A")
    assert chk_ref["status"] == "VERIFIED"
    assert details["bbb_not_in_pxi"] == [36153, 39444]
    assert len(details["map_name_multi_id"]) == 7
    assert any(r["player_id"] == 4458 for r in details["name_mismatches"])


def test_5_delivery_sequence_and_duplicates(quality_result: tuple[list[dict], dict]) -> None:
    checks, details = quality_result
    bbb = details["bbb_summary"]
    chk_bbb = next(c for c in checks if c["check_id"] == "CHK-05A")
    chk_pxi = next(c for c in checks if c["check_id"] == "CHK-05B")
    assert chk_bbb["status"] == "VERIFIED"
    assert bbb["exact_dup_rows"] == 0
    assert bbb["dup_key_ibn"] == 0
    assert bbb["dup_key_over"] == 0
    assert bbb["innings_seq_issues"] == 0
    assert bbb["over_seq_issues"] == 0
    assert bbb["order_consistent"] is True
    assert chk_pxi["status"] == "FAILED"
    assert details["pxi_dup_keys"] == 40


def test_6_extras_and_dismissals_mapping(
    schema: dict, quality_result: tuple[list[dict], dict]
) -> None:
    _, details = quality_result
    bbb = details["bbb_summary"]
    bbb_cols = [f["name"] for f in schema["datasets"]["ball_by_ball.csv"]["fields"]]
    for forbidden in ("is_wide", "runs_bat", "player_out_id", "noballs"):
        assert forbidden not in bbb_cols
    for actual in (
        "runs",
        "extras_type",
        "extras1_runs",
        "extras_2_runs",
        "is_wicket",
        "dismissal_type_id",
        "dismissal_type",
        "dismissed_player_id",
    ):
        assert actual in bbb_cols

    assert bbb["extras_counter"] == {
        "None": 189167,
        "wide": 7714,
        "legbyes": 2748,
        "Overstep": 576,
        "byes": 529,
        "other": 264,
        "Penalty": 1,
    }
    assert len(bbb["anomalous_extras_rows"]) == 4
    assert len(bbb["retired_hurt_rows"]) == 12
    assert len(bbb["missing_dismissed_id_rows"]) == 1


def test_7_legal_vs_illegal_deliveries(quality_result: tuple[list[dict], dict]) -> None:
    _, details = quality_result
    bbb = details["bbb_summary"]
    assert bbb["legal_deliveries"] == 192445
    assert bbb["illegal_deliveries"] == 8554
    assert bbb["legal_deliveries"] + bbb["illegal_deliveries"] == 200999
    assert bbb["batter_balls"] == 193285


def test_8_super_over_identification(quality_result: tuple[list[dict], dict]) -> None:
    _, details = quality_result
    bbb = details["bbb_summary"]
    assert bbb["innings_counts"] == {1: 105727, 2: 95234, 3: 25, 4: 13}
    assert bbb["super_over_matches"] == [34429, 40725, 45512, 48027, 48029, 50359]
    assert details["so_missing_in_bbb"] == [13613, 21176, 28962]
    assert details["tied_no_so"] == [18532]


def test_9_dls_and_revised_overs_interpretation(
    quality_result: tuple[list[dict], dict],
) -> None:
    checks, details = quality_result
    chk_dls = next(c for c in checks if c["check_id"] == "CHK-09A")
    assert chk_dls["status"] == "FAILED"
    assert details["dl_missing_fields"] == [20182, 23674, 24822, 28334]
    matches = pd.read_csv(RAW_DIR / "matches.csv")
    rev_vals = pd.concat(
        [
            matches["first_inn_revised_overs"].dropna(),
            matches["second_inn_revised_overs"].dropna(),
        ]
    )
    assert len(rev_vals) == 50
    assert (rev_vals >= 30).all() and (rev_vals <= 114).all()
    assert (rev_vals % 6 == 0).all()


def test_10_missing_suspicious_and_audit_artifacts(
    quality_result: tuple[list[dict], dict],
) -> None:
    checks, details = quality_result
    bbb = details["bbb_summary"]
    assert bbb["bowl_speed_zero"] == 77861
    assert bbb["bowl_speed_neg"] == 1
    assert bbb["bowl_speed_low_pos"] == 22
    assert bbb["bowl_speed_high"] == 20
    assert bbb["four_flag_mismatch"] == 20
    assert bbb["six_flag_mismatch"] == 3
    assert details["mom_zero"] == 119
    assert len(bbb["single_innings_matches"]) == 22
    assert details["synth_matches_real"] is True
    assert details["hardcoded_mismatch"] is True

    chk_ui = next(c for c in checks if c["check_id"] == "CHK-11C")
    assert chk_ui["status"] == "NOT TESTED"

    # Verify all 6 Phase 1 output artifacts exist and are valid
    expected_artifacts = [
        AUDIT_DIR / "dataset_inventory.json",
        AUDIT_DIR / "schema_summary.json",
        AUDIT_DIR / "data_quality_checks.csv",
        DOCS_DIR / "dataset_inventory.md",
        DOCS_DIR / "data_dictionary.md",
        DOCS_DIR / "data_quality_report.md",
    ]
    for path in expected_artifacts:
        assert path.exists(), f"Missing audit artifact: {path}"
        assert path.stat().st_size > 0, f"Empty audit artifact: {path}"

    inv_loaded = json.loads((AUDIT_DIR / "dataset_inventory.json").read_text(encoding="utf-8"))
    assert inv_loaded["total_rows"] == 141 + 353 + 883 + 28381 + 6413 + 200999 == 237170
    schema_loaded = json.loads((AUDIT_DIR / "schema_summary.json").read_text(encoding="utf-8"))
    assert len(schema_loaded["datasets"]["ball_by_ball.csv"]["fields"]) == 33
    checks_df = pd.read_csv(AUDIT_DIR / "data_quality_checks.csv")
    assert len(checks_df) == len(checks)
    assert set(checks_df["status"]).issubset({"VERIFIED", "WARNING", "FAILED", "NOT TESTED"})


def test_11_chunked_consistency(inventory: dict) -> None:
    inv_small_chunks = build_dataset_inventory(
        raw_dir=RAW_DIR, data_pack_dir=DATA_PACK_DIR, chunk_size=35_000
    )
    assert (
        inv_small_chunks["datasets"]["ball_by_ball.csv"]
        == inventory["datasets"]["ball_by_ball.csv"]
    )
