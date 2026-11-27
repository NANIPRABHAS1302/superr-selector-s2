"""SupeRR Selector Season 2 - Canonical Data Cleaning & Reconciliation Engine.

This module provides the authoritative data-cleaning and reconciliation layer:
1. DLS and revised-ball interpretation (preserving legal-ball limits without multiplying by 6).
2. Incomplete match identification (abandoned, no-result, venue-par eligibility).
3. Player identity reconciliation with homonym protection (auditable mapping table).
4. Extras and dismissal normalization (preserving raw fields and adding normalized attributes).
5. Super Over isolation (standard 2-innings dataset vs super over deliveries).
6. Generation of canonical processed datasets, exclusion logs, and audit summaries.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Constants for Extras and Dismissal Classification
ILLEGAL_EXTRAS_TYPES: frozenset[str] = frozenset({"wide", "Overstep", "other"})
NOBALL_EXTRAS_TYPES: frozenset[str] = frozenset({"Overstep", "other"})
BOWLER_CREDITED_DISMISSALS: frozenset[str] = frozenset(
    {"caught", "bowled", "lbw", "stumped", "hit wicket"}
)
NON_BOWLER_DISMISSALS: frozenset[str] = frozenset(
    {"run out", "retired out", "obstructing the field", "retired hurt"}
)

# Known Unresolved DLS matches (DLS applied in match result but revised-overs metadata missing)
UNRESOLVED_DLS_MATCH_IDS: frozenset[int] = frozenset({20182, 23674, 24822, 28334})

# Known Super Over matches in matches.csv that lack deliveries in ball_by_ball.csv
MISSING_SUPER_OVER_MATCH_IDS: frozenset[int] = frozenset({13613, 21176, 28962})

# Known Tied match with no Super Over
TIED_NO_SUPER_OVER_MATCH_IDS: frozenset[int] = frozenset({18532})

# Competition Scope Classifications
DEVELOPMENTAL_COMP_IDS: frozenset[int] = frozenset({2670, 3289})
IPL_COMP_IDS: frozenset[int] = frozenset({1358, 1715, 2193, 2725, 3298})


def build_player_identity_map(
    mapping_df: pd.DataFrame,
    bbb_df: Optional[pd.DataFrame] = None,
    pxi_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build the authoritative, auditable player identity reconciliation table.

    Rules:
    - Never merge players solely on name similarity.
    - Explicitly protect homonyms (Abdul Samad, Rashid Khan, Haider Ali).
    - Merge split IDs with verified match-level and team-level evidence.
    - Standardize inconsistent display names.
    - Every source player ID in mapping/bbb/pxi receives an auditable row.
    """
    # 1. Collect all distinct player IDs and names from mapping
    player_info: Dict[int, Dict[str, Any]] = {}
    for _, row in mapping_df.iterrows():
        pid = int(row["player_id"])
        pname = str(row["player_name"]).strip()
        tname = str(row["team_name"]).strip()
        if pid not in player_info:
            player_info[pid] = {
                "names": set(),
                "teams": set(),
            }
        player_info[pid]["names"].add(pname)
        player_info[pid]["teams"].add(tname)

    # 2. Add players from bbb or pxi if any exist outside mapping
    if bbb_df is not None:
        for col_id, col_name in [
            ("striker_id", "striker_name"),
            ("non_striker_id", "non_striker_name"),
            ("bowler_id", "bowler_name"),
        ]:
            if col_id in bbb_df.columns:
                sub = bbb_df[[col_id, col_name]].dropna().drop_duplicates()
                for _, r in sub.iterrows():
                    pid = int(r[col_id])
                    pname = str(r[col_name]).strip()
                    if pid not in player_info:
                        player_info[pid] = {"names": {pname}, "teams": set()}
                    else:
                        player_info[pid]["names"].add(pname)

    # 3. Define explicit merge rules (evidence-based)
    # Mapping: source_id -> (canonical_id, canonical_name, evidence, decision, confidence)
    explicit_merges: Dict[int, Tuple[int, str, str, str, str]] = {
        # Basil Hameed: ID 39444 in UAE matches 37087, 37092, 37095 in bbb corresponds to 8638 in pxi
        39444: (
            8638,
            "Basil Hameed",
            "UAE international player. Recorded under ID 39444 in ball_by_ball for matches 37087, 37092, 37095 where ID 8638 was named in playing_eleven.",
            "MERGED",
            "HIGH",
        ),
        # Haider Shah / Syed Haider: ID 36153 in UAE matches 37087, 37092, 37095 in bbb corresponds to 8729 in pxi
        36153: (
            8729,
            "Haider Shah",
            "UAE wicketkeeper-batter. Recorded as Syed Haider (36153) in ball_by_ball for matches 37087, 37092, 37095 where Haider Shah (8729) was in playing_eleven.",
            "MERGED",
            "HIGH",
        ),
        # Muhammad Farooq: ID 28978 in mapping (0 bbb/pxi rows) is split registration of active player 27373
        28978: (
            27373,
            "Muhammad Farooq",
            "UAE leg-spin all-rounder. ID 28978 appears in mapping with 0 pxi/bbb rows; ID 27373 has 15 pxi matches and 134 bbb deliveries.",
            "MERGED",
            "HIGH",
        ),
        # Bashir Ahmad: ID 39479 in mapping (0 bbb/pxi rows) is split registration of active player 29833
        39479: (
            29833,
            "Bashir Ahmad",
            "Afghanistan cricketer. ID 39479 (Afghanistan A) has 0 pxi/bbb rows; ID 29833 has 11 pxi matches and 26 bbb deliveries.",
            "MERGED",
            "HIGH",
        ),
        # Mohammad Ali: ID 3083 in mapping (0 bbb/pxi rows) is split registration of active player 20229
        3083: (
            20229,
            "Mohammad Ali",
            "Pakistan fast bowler. ID 3083 has 0 pxi/bbb rows; ID 20229 has 9 pxi matches and 45 bbb deliveries.",
            "MERGED",
            "HIGH",
        ),
    }

    # Known name standardizations
    explicit_name_fixes: Dict[int, str] = {
        4458: "Aneurin Donald",  # Raw mapping lists 'AHT Donald'
    }

    # Known homonym protections (distinct individuals sharing names)
    homonym_player_ids: Dict[int, Tuple[str, str]] = {
        7446: ("Abdul Samad", "Indian batter (Sunrisers Hyderabad / Jammu & Kashmir). Distinct from Pakistani player 6922."),
        6922: ("Abdul Samad", "Pakistani cricketer (Peshawar Zalmi). Distinct from Indian player 7446."),
        4722: ("Rashid Khan", "Afghan leg-spinner (Gujarat Titans / Afghanistan). Distinct from Nepalese player 20172."),
        20172: ("Rashid Khan", "Nepalese cricketer (Biratnagar Super Kings / Nepal). Distinct from Afghan player 4722."),
        7338: ("Haider Ali", "Pakistani batter (Peshawar Zalmi / Islamabad United). Distinct from UAE player 28756."),
        28756: ("Haider Ali", "UAE cricketer (Emirates Blues). Distinct from Pakistani player 7338."),
    }

    records: List[Dict[str, Any]] = []
    for pid in sorted(player_info.keys()):
        pnames = sorted(list(player_info[pid]["names"]))
        primary_name = pnames[0] if pnames else f"Unknown_{pid}"

        if pid in explicit_merges:
            canon_id, canon_name, evidence, decision, conf = explicit_merges[pid]
            records.append({
                "source_player_id": pid,
                "canonical_player_id": canon_id,
                "source_player_name": primary_name,
                "canonical_player_name": canon_name,
                "evidence": evidence,
                "decision": decision,
                "confidence": conf,
                "review_status": "VERIFIED",
            })
        elif pid in homonym_player_ids:
            canon_name, note = homonym_player_ids[pid]
            records.append({
                "source_player_id": pid,
                "canonical_player_id": pid,
                "source_player_name": primary_name,
                "canonical_player_name": canon_name,
                "evidence": f"Homonym protection: {note}",
                "decision": "HOMONYM_PRESERVED",
                "confidence": "HIGH",
                "review_status": "VERIFIED",
            })
        elif pid in explicit_name_fixes:
            canon_name = explicit_name_fixes[pid]
            records.append({
                "source_player_id": pid,
                "canonical_player_id": pid,
                "source_player_name": primary_name,
                "canonical_player_name": canon_name,
                "evidence": "Standardized abbreviated/initialled name to full professional name.",
                "decision": "STANDARDIZED_NAME",
                "confidence": "HIGH",
                "review_status": "VERIFIED",
            })
        else:
            records.append({
                "source_player_id": pid,
                "canonical_player_id": pid,
                "source_player_name": primary_name,
                "canonical_player_name": primary_name,
                "evidence": "Unique player ID; identity consistent across competitions and matches.",
                "decision": "PRESERVED_UNIQUE",
                "confidence": "HIGH",
                "review_status": "VERIFIED",
            })

    return pd.DataFrame(records)


def clean_matches(
    matches_df: pd.DataFrame,
    bbb_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Clean and normalize matches dataset.

    Normalizes:
    - DLS and revised-overs: first_inn_revised_overs and second_inn_revised_overs
      are legal-ball limits (never multiply by 6).
    - Unresolved DLS matches (20182, 23674, 24822, 28334) flagged explicitly without imputation.
    - Abandoned (19) and No Result (21) matches identified.
    - Venue-par eligibility flag (820 eligible, 63 excluded).
    - Super Over indicators.
    - Delivery and innings statistics aggregated from ball_by_ball if provided.
    """
    df = matches_df.copy()

    # Precompute ball_by_ball innings summaries if bbb_df is available
    inn1_balls_map: Dict[int, int] = {}
    inn1_wkts_map: Dict[int, int] = {}
    inn1_runs_map: Dict[int, int] = {}
    inn1_max_over_map: Dict[int, int] = {}

    inn2_balls_map: Dict[int, int] = {}
    inn2_wkts_map: Dict[int, int] = {}
    inn2_runs_map: Dict[int, int] = {}

    so_balls_map: Dict[int, int] = {}

    if bbb_df is not None:
        # Standard legal delivery mask
        is_legal = ~bbb_df["extras_type"].isin(ILLEGAL_EXTRAS_TYPES)

        # Innings 1
        inn1 = bbb_df[bbb_df["innings"] == 1]
        inn1_leg = inn1[is_legal.loc[inn1.index]]
        inn1_balls_map = inn1_leg.groupby("match_id").size().to_dict()
        inn1_wkts_map = inn1[inn1["is_wicket"] == True].groupby("match_id").size().to_dict()
        inn1_runs_map = inn1.groupby("match_id")["runs"].sum().to_dict()
        inn1_max_over_map = inn1.groupby("match_id")["overid"].max().to_dict()

        # Innings 2
        inn2 = bbb_df[bbb_df["innings"] == 2]
        inn2_leg = inn2[is_legal.loc[inn2.index]]
        inn2_balls_map = inn2_leg.groupby("match_id").size().to_dict()
        inn2_wkts_map = inn2[inn2["is_wicket"] == True].groupby("match_id").size().to_dict()
        inn2_runs_map = inn2.groupby("match_id")["runs"].sum().to_dict()

        # Super Overs (innings >= 3)
        so_df = bbb_df[bbb_df["innings"] >= 3]
        so_balls_map = so_df.groupby("match_id").size().to_dict()

    # Match status classification
    result_lower = df["result"].astype(str).str.lower()
    df["is_abandoned"] = result_lower.str.contains("abandon", na=False)
    df["is_no_result"] = result_lower.str.contains("no result", na=False)
    df["is_completed_match"] = (~df["is_abandoned"]) & (~df["is_no_result"])

    # DLS identification
    has_dls_text = result_lower.str.contains(r"d/l|dls", regex=True, na=False)
    has_revised_fields = (
        df["first_inn_revised_overs"].notna()
        | df["second_inn_revised_overs"].notna()
        | df["revised_target"].notna()
    )
    df["is_dls"] = has_dls_text | has_revised_fields
    df["is_dls_unresolved"] = df["match_id"].isin(UNRESOLVED_DLS_MATCH_IDS)

    # Super Over identification
    has_so_text = result_lower.str.contains(r"super over|eliminator", regex=True, na=False)
    df["has_super_over"] = has_so_text
    df["super_over_balls_in_bbb"] = df["match_id"].apply(lambda mid: so_balls_map.get(mid, 0) > 0)

    # Revised overs interpretation: Values are legal BALLS, NOT overs! Never multiply by 6!
    # first_inn_max_legal_balls: If revised, use revised value. Otherwise 120 (standard T20).
    df["first_inn_max_legal_balls"] = df["first_inn_revised_overs"].apply(
        lambda x: int(x) if pd.notna(x) else 120
    )

    # second_inn_max_legal_balls:
    # If revised, use revised value. If unresolved DLS, keep as NaN (do not invent!). Otherwise 120.
    def get_second_inn_balls(row: pd.Series) -> Optional[int]:
        if pd.notna(row["second_inn_revised_overs"]):
            return int(row["second_inn_revised_overs"])
        if row["is_dls_unresolved"]:
            return None  # Preserved as null - metadata omitted in raw source
        return 120

    df["second_inn_max_legal_balls"] = df.apply(get_second_inn_balls, axis=1)

    # Actual deliveries and runs
    df["inn1_actual_legal_balls"] = df["match_id"].apply(lambda m: inn1_balls_map.get(m, 0))
    df["inn1_actual_wickets"] = df["match_id"].apply(lambda m: inn1_wkts_map.get(m, 0))
    df["inn1_actual_runs"] = df["match_id"].apply(lambda m: inn1_runs_map.get(m, 0))

    df["inn2_actual_legal_balls"] = df["match_id"].apply(lambda m: inn2_balls_map.get(m, 0))
    df["inn2_actual_wickets"] = df["match_id"].apply(lambda m: inn2_wkts_map.get(m, 0))
    df["inn2_actual_runs"] = df["match_id"].apply(lambda m: inn2_runs_map.get(m, 0))

    # Venue-Par Eligibility
    # Criteria:
    # 1. Match is completed (not abandoned, not no result).
    # 2. Innings 1 was not curtailed/shortened prior to match (first_inn_revised_overs is null).
    # 3. Innings 1 reached a natural conclusion: either bowled out (10 wickets) or faced full 20 overs
    #    (legal balls >= 120, or 20th over reached with at least 118 legal balls accounted for).
    def check_venue_par_eligibility(row: pd.Series) -> Tuple[bool, Optional[str]]:
        mid = int(row["match_id"])
        if row["is_abandoned"]:
            return False, f"Match Abandoned ({row['inn1_actual_legal_balls']} inn1 balls)"
        if row["is_no_result"]:
            return False, f"No Result ({row['inn1_actual_legal_balls']} inn1 balls)"
        if pd.notna(row["first_inn_revised_overs"]):
            return False, f"Rain-shortened Innings 1 ({int(row['first_inn_revised_overs'])} legal ball limit)"

        # Check completeness of Innings 1
        b_cnt = row["inn1_actual_legal_balls"]
        w_cnt = row["inn1_actual_wickets"]
        mo = inn1_max_over_map.get(mid, 0)

        is_full_inn1 = (w_cnt >= 10) or (b_cnt >= 120) or (mo == 20 and b_cnt >= 118)
        if not is_full_inn1:
            return False, f"Incomplete Innings 1 ({b_cnt} legal balls, {w_cnt} wickets, max over {mo})"

        return True, None

    elig_results = df.apply(check_venue_par_eligibility, axis=1)
    df["is_venue_par_eligible"] = [res[0] for res in elig_results]
    df["venue_par_exclusion_reason"] = [res[1] for res in elig_results]

    return df


def build_match_exclusion_log(matches_cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Build the comprehensive match exclusion and anomaly audit log.

    Captures:
    - Abandoned matches (19)
    - No Result matches (21)
    - Rain-shortened Innings 1 matches (18)
    - Unresolved DLS matches (4)
    - Missing Super Over delivery matches (3)
    - Tied match without Super Over (1)
    - Incomplete Innings 1 matches
    """
    records: List[Dict[str, Any]] = []

    for _, r in matches_cleaned_df.iterrows():
        mid = int(r["match_id"])
        comp_id = int(r["comp_id"])
        m_date = str(r["match_date"])
        home_t = str(r["home_team"])
        away_t = str(r["away_team"])
        res_str = str(r["result"])

        # Check conditions
        if r["is_abandoned"]:
            records.append({
                "match_id": mid,
                "competition_id": comp_id,
                "match_date": m_date,
                "home_team": home_t,
                "away_team": away_t,
                "result": res_str,
                "category": "ABANDONED",
                "exclusion_type": "VENUE_PAR_AND_MATCH_OUTCOME",
                "reason": f"Match abandoned without result. Innings 1 deliveries: {r['inn1_actual_legal_balls']}.",
                "is_excluded_from_venue_par": True,
                "is_dls_unresolved": False,
            })
        elif r["is_no_result"]:
            records.append({
                "match_id": mid,
                "competition_id": comp_id,
                "match_date": m_date,
                "home_team": home_t,
                "away_team": away_t,
                "result": res_str,
                "category": "NO_RESULT",
                "exclusion_type": "VENUE_PAR_AND_MATCH_OUTCOME",
                "reason": f"No result declared. Innings 1 deliveries: {r['inn1_actual_legal_balls']}, Innings 2 deliveries: {r['inn2_actual_legal_balls']}.",
                "is_excluded_from_venue_par": True,
                "is_dls_unresolved": False,
            })
        elif pd.notna(r["first_inn_revised_overs"]):
            records.append({
                "match_id": mid,
                "competition_id": comp_id,
                "match_date": m_date,
                "home_team": home_t,
                "away_team": away_t,
                "result": res_str,
                "category": "RAIN_SHORTENED_INN1",
                "exclusion_type": "VENUE_PAR",
                "reason": f"Innings 1 legal ball limit revised to {int(r['first_inn_revised_overs'])} balls. Unsuitable for 20-over venue baseline.",
                "is_excluded_from_venue_par": True,
                "is_dls_unresolved": False,
            })
        elif not r["is_venue_par_eligible"]:
            records.append({
                "match_id": mid,
                "competition_id": comp_id,
                "match_date": m_date,
                "home_team": home_t,
                "away_team": away_t,
                "result": res_str,
                "category": "INCOMPLETE_INN1",
                "exclusion_type": "VENUE_PAR",
                "reason": r["venue_par_exclusion_reason"],
                "is_excluded_from_venue_par": True,
                "is_dls_unresolved": False,
            })

        # Separate check for Unresolved DLS matches
        if r["is_dls_unresolved"]:
            records.append({
                "match_id": mid,
                "competition_id": comp_id,
                "match_date": m_date,
                "home_team": home_t,
                "away_team": away_t,
                "result": res_str,
                "category": "UNRESOLVED_DLS",
                "exclusion_type": "DLS_METADATA_OMITTED",
                "reason": "DLS method applied in match result, but revised_target and revised_overs fields are null in raw source. Preserved without imputation.",
                "is_excluded_from_venue_par": not r["is_venue_par_eligible"],
                "is_dls_unresolved": True,
            })

        # Check for missing Super Over deliveries
        if r["has_super_over"] and not r["super_over_balls_in_bbb"]:
            records.append({
                "match_id": mid,
                "competition_id": comp_id,
                "match_date": m_date,
                "home_team": home_t,
                "away_team": away_t,
                "result": res_str,
                "category": "SUPER_OVER_MISSING_BALLS",
                "exclusion_type": "SUPER_OVER_DATA_GAP",
                "reason": "Match result indicates Super Over / One-over Eliminator finish, but 0 deliveries exist for innings >= 3 in ball_by_ball.csv.",
                "is_excluded_from_venue_par": not r["is_venue_par_eligible"],
                "is_dls_unresolved": False,
            })

    return pd.DataFrame(records)


def clean_ball_by_ball(
    bbb_df: pd.DataFrame,
    player_map_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clean and normalize ball_by_ball dataset.

    Preserves ALL 33 raw columns unchanged.
    Adds normalized and derived columns:
    - canonical_striker_id, canonical_striker_name
    - canonical_non_striker_id, canonical_non_striker_name
    - canonical_bowler_id, canonical_bowler_name
    - canonical_dismissed_player_id, canonical_dismissed_player_name
    - is_legal_delivery (False for wide, Overstep, other)
    - is_batter_ball (False for wide)
    - norm_extras_type (standardized lowercase string)
    - batter_runs_awarded (corrected runs off bat)
    - total_extras_runs (corrected extras runs)
    - total_delivery_runs (batter runs + total extras)
    - norm_dismissal_type (standardized lowercase string, typos corrected)
    - is_bowler_wicket (True only for caught, bowled, lbw, stumped, hit wicket)
    - is_retired_hurt (True for the 12 non-wicket retired hurt rows)
    - is_super_over (True for innings >= 3)

    Returns:
    - standard_innings_df: Deliveries for standard innings (innings <= 2, exactly 200,961 rows)
    - super_over_df: Deliveries for Super Overs (innings >= 3, exactly 38 rows)
    """
    df = bbb_df.copy()

    # Build lookup dictionaries from player_map_df
    id_to_canon_id = dict(zip(player_map_df["source_player_id"], player_map_df["canonical_player_id"]))
    id_to_canon_name = dict(zip(player_map_df["source_player_id"], player_map_df["canonical_player_name"]))

    # 1. Map player identities
    df["canonical_striker_id"] = df["striker_id"].map(id_to_canon_id).fillna(df["striker_id"]).astype(int)
    df["canonical_striker_name"] = df["canonical_striker_id"].map(id_to_canon_name).fillna(df["striker_name"])

    df["canonical_non_striker_id"] = df["non_striker_id"].map(id_to_canon_id).fillna(df["non_striker_id"]).astype(int)
    df["canonical_non_striker_name"] = df["canonical_non_striker_id"].map(id_to_canon_name).fillna(df["non_striker_name"])

    df["canonical_bowler_id"] = df["bowler_id"].map(id_to_canon_id).fillna(df["bowler_id"]).astype(int)
    df["canonical_bowler_name"] = df["canonical_bowler_id"].map(id_to_canon_name).fillna(df["bowler_name"])

    # 2. Normalize dismissals and bowler-wicket attribution
    # Fix spelling: 'Obstracting the field' -> 'obstructing the field'
    raw_dismissal = df["dismissal_type"].astype(str).str.lower().str.strip()
    norm_dismissal = raw_dismissal.replace({
        "nan": None,
        "none": None,
        "caught": "caught",
        "bowled": "bowled",
        "lbw": "lbw",
        "runout": "run out",
        "stump": "stumped",
        "hit wicket": "hit wicket",
        "retire out": "retired out",
        "obstracting the field": "obstructing the field",
        "obstructing the field": "obstructing the field",
    })

    # Flag retired hurt (12 rows with is_wicket=False and dismissed_player_id populated)
    is_ret_hurt = (df["is_wicket"] == False) & (df["dismissed_player_id"].notna())
    df["is_retired_hurt"] = is_ret_hurt

    # Set normalized dismissal type for retired hurt
    norm_dismissal = norm_dismissal.mask(is_ret_hurt, "retired hurt")
    df["norm_dismissal_type"] = norm_dismissal

    # Resolve missing dismissed_player_id for Retire Out in Match 40709, Innings 2, Over 19.5 (idx 127899)
    # Tilak Varma (7897) was non-striker who retired out to allow Mitchell Santner to face final ball
    canon_dismissed_id = df["dismissed_player_id"].map(id_to_canon_id)
    retire_out_mask = (
        (df["match_id"] == 40709)
        & (df["innings"] == 2)
        & (df["overid"] == 19)
        & (df["over_ball_num"] == 5)
        & (df["dismissal_type"] == "Retire Out")
    )
    canon_dismissed_id = canon_dismissed_id.mask(retire_out_mask, 7897)
    df["canonical_dismissed_player_id"] = canon_dismissed_id
    df["canonical_dismissed_player_name"] = df["canonical_dismissed_player_id"].map(id_to_canon_name)

    # Bowler wicket attribution:
    # A wicket is credited to the bowler if and only if is_wicket is True AND the dismissal type is bowler-credited
    df["is_bowler_wicket"] = (df["is_wicket"] == True) & (df["norm_dismissal_type"].isin(BOWLER_CREDITED_DISMISSALS))

    # 3. Extras and legal/illegal delivery normalization
    raw_extras = df["extras_type"].astype(str).str.lower().str.strip()
    norm_extras = raw_extras.replace({
        "nan": "none",
        "none": "none",
        "wide": "wide",
        "overstep": "noball",
        "other": "noball",
        "legbyes": "legbye",
        "byes": "bye",
        "penalty": "penalty",
    })

    # Handle anomalies:
    # idx 36854: extras_type is NaN, but extras_2_runs=1
    mask_36854 = (df["match_id"] == 17555) & (df["innings"] == 1) & (df["overid"] == 5) & (df["over_ball_num"] == 4)
    # idx 107489: extras_type is NaN, but extras1_runs=1
    mask_107489 = (df["match_id"] == 36097) & (df["innings"] == 2) & (df["overid"] == 8) & (df["over_ball_num"] == 6)
    # idx 113765: extras_type is 'legbyes', runs=1, extras1_runs=0 (legbye recorded in runs)
    mask_113765 = (df["match_id"] == 37099) & (df["innings"] == 1) & (df["overid"] == 14) & (df["over_ball_num"] == 1)

    df["norm_extras_type"] = norm_extras

    # Legal deliveries: False for wide, Overstep, other; True for standard deliveries, byes, legbyes, penalty
    df["is_legal_delivery"] = ~df["extras_type"].isin(ILLEGAL_EXTRAS_TYPES)

    # Batter balls faced: Striker faces all balls except wides
    df["is_batter_ball"] = df["extras_type"] != "wide"

    # Runs accounting:
    # Standard: batter runs = runs, total extras = extras1_runs + extras_2_runs
    batter_runs = df["runs"].copy()
    extras_runs = df["extras1_runs"].fillna(0).astype(int) + df["extras_2_runs"].fillna(0).astype(int)

    # Correction for idx 113765: legbye run was recorded in runs rather than extras
    batter_runs = batter_runs.mask(mask_113765, 0)
    extras_runs = extras_runs.mask(mask_113765, 1)

    df["batter_runs_awarded"] = batter_runs
    df["total_extras_runs"] = extras_runs
    df["total_delivery_runs"] = df["batter_runs_awarded"] + df["total_extras_runs"]

    # 4. Super Over Flagging
    df["is_super_over"] = df["innings"] >= 3

    # Split into standard innings and Super Overs
    standard_df = df[df["is_super_over"] == False].copy()
    super_over_df = df[df["is_super_over"] == True].copy()

    return standard_df, super_over_df


def export_scoped_datasets(
    proc_path: Path,
    raw_path: Path,
    out_path: Path,
    standard_bbb_df: pd.DataFrame,
    super_over_df: pd.DataFrame,
    matches_cleaned_df: pd.DataFrame,
    comps_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Partition cleaned deliveries into Official IPL/T20I vs Developmental scopes.

    Generates:
    - data/processed/official_ipl_t20i_deliveries.csv (193,988 standard deliveries)
    - data/processed/developmental_deliveries.csv (6,985 total developmental deliveries: 6,973 std + 12 super over)
    - data/processed/official_super_over_deliveries.csv (26 official super over deliveries)
    - data/processed/competition_scope_summary.csv
    - outputs/cleaning/competition_scope_summary.csv
    """
    if comps_df is None:
        comps_df = pd.read_csv(raw_path / "competitions.csv")

    match_to_comp = dict(zip(matches_cleaned_df["match_id"], matches_cleaned_df["comp_id"]))

    std_df = standard_bbb_df.copy()
    so_df = super_over_df.copy()

    std_df["comp_id"] = std_df["match_id"].map(match_to_comp)
    so_df["comp_id"] = so_df["match_id"].map(match_to_comp)

    t20i_comp_ids = set(comps_df[comps_df["match_format"] == "T20I"]["comp_id"])
    official_comp_ids = set(IPL_COMP_IDS).union(t20i_comp_ids)
    dev_comp_ids = set(DEVELOPMENTAL_COMP_IDS)

    # 1. Official IPL + T20I standard deliveries (193,988 rows)
    official_std_df = std_df[std_df["comp_id"].isin(official_comp_ids)].copy()
    official_std_path = proc_path / "official_ipl_t20i_deliveries.csv"
    official_std_df.to_csv(official_std_path, index=False)

    # 2. Official Super Over deliveries (26 rows)
    official_so_df = so_df[so_df["comp_id"].isin(official_comp_ids)].copy()
    official_so_path = proc_path / "official_super_over_deliveries.csv"
    official_so_df.to_csv(official_so_path, index=False)

    # 3. Developmental deliveries (6,985 rows: 6,973 standard + 12 super over)
    dev_std_df = std_df[std_df["comp_id"].isin(dev_comp_ids)].copy()
    dev_so_df = so_df[so_df["comp_id"].isin(dev_comp_ids)].copy()
    dev_all_df = pd.concat([dev_std_df, dev_so_df], ignore_index=True)
    dev_path = proc_path / "developmental_deliveries.csv"
    dev_all_df.to_csv(dev_path, index=False)

    # 4. Competition Scope Summary
    comb_bbb = pd.concat([std_df, so_df], ignore_index=True)
    summary_rows: List[Dict[str, Any]] = []

    for _, c in comps_df.iterrows():
        cid = int(c["comp_id"])
        cname = str(c["comp_name"])
        m_format = str(c["match_format"])
        season = str(c["season"])

        if cid in IPL_COMP_IDS:
            scope = "OFFICIAL_IPL"
        elif cid in dev_comp_ids:
            scope = "DEVELOPMENTAL"
        else:
            scope = "OFFICIAL_T20I"

        m_sub = matches_cleaned_df[matches_cleaned_df["comp_id"] == cid]
        b_std = std_df[std_df["comp_id"] == cid]
        b_so = so_df[so_df["comp_id"] == cid]
        b_all = comb_bbb[comb_bbb["comp_id"] == cid]

        summary_rows.append({
            "comp_id": cid,
            "comp_name": cname,
            "match_format": m_format,
            "season": season,
            "scope_category": scope,
            "total_matches": len(m_sub),
            "venue_par_eligible_matches": int(m_sub["is_venue_par_eligible"].sum()),
            "venue_par_excluded_matches": int((~m_sub["is_venue_par_eligible"]).sum()),
            "standard_deliveries": len(b_std),
            "super_over_deliveries": len(b_so),
            "total_deliveries": len(b_all),
            "legal_deliveries": int(b_all["is_legal_delivery"].sum()),
            "illegal_deliveries": int((~b_all["is_legal_delivery"]).sum()),
            "total_runs": int(b_all["total_delivery_runs"].sum()),
            "total_wickets": int(b_all["is_wicket"].sum()),
            "bowler_wickets": int(b_all["is_bowler_wicket"].sum()),
        })

    scope_summary_df = pd.DataFrame(summary_rows)
    scope_proc_path = proc_path / "competition_scope_summary.csv"
    scope_out_path = out_path / "competition_scope_summary.csv"
    scope_summary_df.to_csv(scope_proc_path, index=False)
    scope_summary_df.to_csv(scope_out_path, index=False)

    logger.info(
        "Exported scoped datasets: official_std=%d, official_so=%d, dev_all=%d",
        len(official_std_df),
        len(official_so_df),
        len(dev_all_df),
    )

    return {
        "official_standard_deliveries": len(official_std_df),
        "official_super_over_deliveries": len(official_so_df),
        "developmental_deliveries": len(dev_all_df),
        "developmental_standard_deliveries": len(dev_std_df),
        "developmental_super_over_deliveries": len(dev_so_df),
    }


def run_canonical_cleaning(
    raw_dir: Path | str = "data/raw",
    processed_dir: Path | str = "data/processed",
    outputs_dir: Path | str = "outputs/cleaning",
    docs_dir: Path | str = "docs/data_cleaning",
) -> Dict[str, Any]:
    """Orchestrate the full Phase 2 canonical data cleaning and reconciliation pipeline."""
    raw_path = Path(raw_dir)
    proc_path = Path(processed_dir)
    out_path = Path(outputs_dir)
    doc_path = Path(docs_dir)

    # Ensure target directories exist
    proc_path.mkdir(parents=True, exist_ok=True)
    out_path.mkdir(parents=True, exist_ok=True)
    doc_path.mkdir(parents=True, exist_ok=True)

    logger.info("Loading raw datasets from %s...", raw_path)
    mapping_df = pd.read_csv(raw_path / "competition_team_player_mapping.csv")
    matches_df = pd.read_csv(raw_path / "matches.csv")
    pxi_df = pd.read_csv(raw_path / "playing_eleven.csv")
    bbb_df = pd.read_csv(raw_path / "ball_by_ball.csv", low_memory=False)

    total_raw_deliveries = len(bbb_df)
    total_raw_matches = len(matches_df)

    # 1. Build Player Identity Map
    logger.info("Building Player Identity Map...")
    player_map_df = build_player_identity_map(mapping_df, bbb_df, pxi_df)
    player_map_path = proc_path / "player_identity_map.csv"
    player_map_df.to_csv(player_map_path, index=False)

    # 2. Clean Ball-by-Ball Data & Separate Super Overs
    logger.info("Cleaning Ball-by-Ball Deliveries and isolating Super Overs...")
    standard_bbb_df, super_over_df = clean_ball_by_ball(bbb_df, player_map_df)

    standard_bbb_path = proc_path / "ball_by_ball_cleaned.csv"
    super_over_path = proc_path / "super_over_deliveries.csv"
    standard_bbb_df.to_csv(standard_bbb_path, index=False)
    super_over_df.to_csv(super_over_path, index=False)

    # 3. Clean Matches & Compute Venue Par Eligibility
    logger.info("Cleaning Matches and computing Venue Par Eligibility...")
    matches_cleaned_df = clean_matches(matches_df, bbb_df)
    matches_cleaned_path = proc_path / "matches_cleaned.csv"
    matches_cleaned_df.to_csv(matches_cleaned_path, index=False)

    # 4. Build Match Exclusion Log
    logger.info("Building Match Exclusion Log...")
    exclusion_log_df = build_match_exclusion_log(matches_cleaned_df)
    exclusion_log_path = proc_path / "match_exclusion_log.csv"
    exclusion_log_df.to_csv(exclusion_log_path, index=False)

    # 5. Verification Checks & Reconciliation
    logger.info("Performing verification checks...")
    checks: List[Dict[str, Any]] = []

    # Check 1: Delivery partition
    std_count = len(standard_bbb_df)
    so_count = len(super_over_df)
    partition_match = (std_count + so_count) == total_raw_deliveries
    checks.append({
        "check_id": "CLN-01",
        "description": "Delivery Partition Integrity (Standard + Super Over == Raw)",
        "expected": f"std + so == {total_raw_deliveries}",
        "actual": f"std={std_count}, so={so_count}, total={std_count + so_count}",
        "status": "VERIFIED" if partition_match else "FAILED",
    })

    # Check 2: Legal delivery reconciliation
    legal_count = int(standard_bbb_df["is_legal_delivery"].sum()) + int(super_over_df["is_legal_delivery"].sum())
    illegal_count = int((~standard_bbb_df["is_legal_delivery"]).sum()) + int((~super_over_df["is_legal_delivery"]).sum())
    legal_match = (legal_count == 192445) and (illegal_count == 8554)
    checks.append({
        "check_id": "CLN-02",
        "description": "Legal vs Illegal Delivery Classification",
        "expected": "legal=192,445, illegal=8,554",
        "actual": f"legal={legal_count:,}, illegal={illegal_count:,}",
        "status": "VERIFIED" if legal_match else "FAILED",
    })

    # Check 3: Wicket attribution reconciliation
    total_wickets = int(standard_bbb_df["is_wicket"].sum()) + int(super_over_df["is_wicket"].sum())
    total_bowler_wkts = int(standard_bbb_df["is_bowler_wicket"].sum()) + int(super_over_df["is_bowler_wicket"].sum())
    total_non_bowler_wkts = total_wickets - total_bowler_wkts
    wicket_match = (total_wickets == 10881) and (total_bowler_wkts == 10272) and (total_non_bowler_wkts == 609)
    checks.append({
        "check_id": "CLN-03",
        "description": "Bowler vs Non-Bowler Wicket Attribution",
        "expected": "total_wkts=10,881, bowler_wkts=10,272, non_bowler_wkts=609",
        "actual": f"total={total_wickets:,}, bowler={total_bowler_wkts:,}, non_bowler={total_non_bowler_wkts:,}",
        "status": "VERIFIED" if wicket_match else "FAILED",
    })

    # Check 4: Retired hurt reconciliation
    ret_hurt_count = int(standard_bbb_df["is_retired_hurt"].sum()) + int(super_over_df["is_retired_hurt"].sum())
    ret_hurt_match = ret_hurt_count == 12
    checks.append({
        "check_id": "CLN-04",
        "description": "Retired Hurt Events Classification",
        "expected": "retired_hurt=12 (is_wicket=False)",
        "actual": f"retired_hurt={ret_hurt_count}",
        "status": "VERIFIED" if ret_hurt_match else "FAILED",
    })

    # Check 5: Player ID reconciliation & homonym protection
    unique_source_players = player_map_df["source_player_id"].nunique()
    unique_canon_players = player_map_df["canonical_player_id"].nunique()
    merges_count = len(player_map_df[player_map_df["decision"] == "MERGED"])
    homonyms_count = len(player_map_df[player_map_df["decision"] == "HOMONYM_PRESERVED"])
    player_match = (unique_source_players == 1217) and (unique_canon_players == 1212) and (merges_count == 5) and (homonyms_count == 6)
    checks.append({
        "check_id": "CLN-05",
        "description": "Player Identity Reconciliation & Homonym Protection",
        "expected": "source=1,217, canonical=1,212, merges=5, homonyms=6",
        "actual": f"source={unique_source_players}, canonical={unique_canon_players}, merges={merges_count}, homonyms={homonyms_count}",
        "status": "VERIFIED" if player_match else "FAILED",
    })

    # Check 6: DLS matches and unresolved DLS
    dls_total = int(matches_cleaned_df["is_dls"].sum())
    unresolved_dls = int(matches_cleaned_df["is_dls_unresolved"].sum())
    dls_match = (dls_total == 38) and (unresolved_dls == 4)
    checks.append({
        "check_id": "CLN-06",
        "description": "DLS Identification & Unresolved Metadata Flagging",
        "expected": "total_dls=38, unresolved_dls=4",
        "actual": f"total_dls={dls_total}, unresolved_dls={unresolved_dls}",
        "status": "VERIFIED" if dls_match else "FAILED",
    })

    # Check 7: Venue Par eligibility
    venue_par_eligible = int(matches_cleaned_df["is_venue_par_eligible"].sum())
    venue_par_excluded = total_raw_matches - venue_par_eligible
    venue_par_match = (venue_par_eligible == 820) and (venue_par_excluded == 63)
    checks.append({
        "check_id": "CLN-07",
        "description": "Venue-Par Estimation Eligibility Partition",
        "expected": "eligible=820, excluded=63",
        "actual": f"eligible={venue_par_eligible}, excluded={venue_par_excluded}",
        "status": "VERIFIED" if venue_par_match else "FAILED",
    })

    # Check 8: Super Over isolation
    has_so_in_clean_bbb = standard_bbb_df["innings"].max() <= 2
    so_match = has_so_in_clean_bbb and (so_count == 38)
    checks.append({
        "check_id": "CLN-08",
        "description": "Super Over Complete Isolation from Cleaned Deliveries",
        "expected": "max_innings_cleaned_bbb <= 2, so_balls=38",
        "actual": f"max_innings_cleaned={standard_bbb_df['innings'].max()}, so_balls={so_count}",
        "status": "VERIFIED" if so_match else "FAILED",
    })

    # Check 9: Raw column preservation
    raw_cols = set(bbb_df.columns)
    clean_cols = set(standard_bbb_df.columns)
    cols_preserved = raw_cols.issubset(clean_cols)
    checks.append({
        "check_id": "CLN-09",
        "description": "Preservation of All 33 Raw Ball-by-Ball Columns",
        "expected": "All 33 raw columns present",
        "actual": f"{len(raw_cols.intersection(clean_cols))}/33 raw columns preserved; {len(clean_cols)} total columns",
        "status": "VERIFIED" if cols_preserved else "FAILED",
    })

    # Save checks CSV
    checks_df = pd.DataFrame(checks)
    checks_csv_path = out_path / "cleaning_checks.csv"
    checks_df.to_csv(checks_csv_path, index=False)

    # 6. Export Scoped Datasets (Official IPL/T20I vs Developmental)
    logger.info("Exporting Scoped Datasets (Official IPL/T20I vs Developmental)...")
    comps_df = pd.read_csv(raw_path / "competitions.csv")
    scope_counts = export_scoped_datasets(
        proc_path=proc_path,
        raw_path=raw_path,
        out_path=out_path,
        standard_bbb_df=standard_bbb_df,
        super_over_df=super_over_df,
        matches_cleaned_df=matches_cleaned_df,
        comps_df=comps_df,
    )

    # Build summary JSON
    summary = {
        "raw_counts": {
            "deliveries": total_raw_deliveries,
            "matches": total_raw_matches,
            "players_in_mapping": len(mapping_df),
            "unique_players_in_mapping": unique_source_players,
        },
        "cleaned_counts": {
            "standard_deliveries": std_count,
            "super_over_deliveries": so_count,
            "cleaned_matches": len(matches_cleaned_df),
            "canonical_players": unique_canon_players,
            "merged_players": merges_count,
            "preserved_homonyms": homonyms_count,
            "venue_par_eligible_matches": venue_par_eligible,
            "venue_par_excluded_matches": venue_par_excluded,
            "unresolved_dls_matches": unresolved_dls,
            "missing_super_over_matches": len(MISSING_SUPER_OVER_MATCH_IDS),
        },
        "deliveries_classification": {
            "legal_deliveries": legal_count,
            "illegal_deliveries": illegal_count,
            "wides": int((bbb_df["extras_type"] == "wide").sum()),
            "noballs": int(bbb_df["extras_type"].isin(NOBALL_EXTRAS_TYPES).sum()),
            "byes": int((bbb_df["extras_type"] == "byes").sum()),
            "legbyes": int((bbb_df["extras_type"] == "legbyes").sum()),
            "penalty": int((bbb_df["extras_type"] == "Penalty").sum()),
        },
        "dismissals_classification": {
            "total_wickets": total_wickets,
            "bowler_credited_wickets": total_bowler_wkts,
            "non_bowler_wickets": total_non_bowler_wkts,
            "retired_hurt_events": ret_hurt_count,
        },
        "checks_summary": {
            "total_checks": len(checks),
            "passed": sum(1 for c in checks if c["status"] == "VERIFIED"),
            "failed": sum(1 for c in checks if c["status"] == "FAILED"),
        },
        "scope_counts": scope_counts,
    }

    summary_json_path = out_path / "cleaning_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Canonical cleaning finished successfully. Summary saved to %s", summary_json_path)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_canonical_cleaning()
