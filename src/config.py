from pathlib import Path

DATA_DIR = Path("Data Pack")
OUT_TABLES = Path("outputs/tables")
OUT_FIGS = Path("outputs/figures")
OUT_REPORT = Path("outputs/SupeRR_Selector_S2_Methodology_Report.md")
OUT_SYNTH = Path("outputs/synthetic_sample_data.csv")

OUT_TABLES.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)

IPL_TEAMS = {1, 2, 3, 4, 5, 7, 8, 242, 3508, 3509}
TIER1_INTL = {17, 18, 19, 20, 22, 25, 27, 28, 78}
TIER2_INTL = {21, 23, 72, 24, 26}

HIGH_PRESSURE_THRESHOLD = 0.65
BAYES_PRIOR_K = 150.0
MIN_HP_BALLS = 220
MIN_HP_MATCHES = 20
MIN_OPP_WEIGHT = 0.95

def get_opp_weight(team_id: int) -> float:
    if team_id in IPL_TEAMS:
        return 1.25
    elif team_id in TIER1_INTL:
        return 1.05
    elif team_id in TIER2_INTL:
        return 0.75
    return 0.50
