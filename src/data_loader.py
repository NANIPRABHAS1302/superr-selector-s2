import pandas as pd
import numpy as np
from src.config import DATA_DIR, get_opp_weight

def load_and_prepare_data():
    comps = pd.read_csv(DATA_DIR / "competitions.csv")
    teams = pd.read_csv(DATA_DIR / "teams.csv")
    matches = pd.read_csv(DATA_DIR / "matches.csv")
    mapping = pd.read_csv(DATA_DIR / "competition_team_player_mapping.csv")
    bbb = pd.read_csv(DATA_DIR / "ball_by_ball.csv", low_memory=False)

    bbb = bbb.merge(
        matches[['match_id', 'comp_id', 'venue_id', 'knock_out',
                 'first_inn_revised_overs', 'second_inn_revised_overs',
                 'revised_target', 'win_team_id']],
        on='match_id', how='left'
    )
    bbb = bbb.merge(comps[['comp_id', 'comp_name', 'match_format', 'season']], on='comp_id', how='left')
    bbb = bbb.sort_values(['match_id', 'innings', 'overid', 'over_ball_num', 'innings_ball_num']).reset_index(drop=True)

    bbb['total_runs'] = bbb['runs'] + bbb['extras1_runs'].fillna(0) + bbb['extras_2_runs'].fillna(0)
    bbb['is_wide'] = bbb['extras_type'] == 'wide'
    bbb['is_noball'] = bbb['extras_type'].isin(['Overstep', 'other'])
    bbb['is_legal'] = ~(bbb['is_wide'] | bbb['is_noball'])
    bbb['batter_ball'] = ~bbb['is_wide']
    bbb['bowler_ball'] = bbb['is_legal']
    bbb['bowler_runs'] = bbb['runs'] + np.where(bbb['is_wide'] | bbb['is_noball'], bbb['extras1_runs'].fillna(0), 0)

    non_bowler_dismissals = ['RunOut', 'Retire Out', 'Obstracting the field', 'Obstructing the field']
    bbb['bowler_wicket'] = bbb['is_wicket'] & (~bbb['dismissal_type'].isin(non_bowler_dismissals))
    bbb['batter_wicket'] = bbb['is_wicket'] & (bbb['dismissed_player_id'] == bbb['striker_id'])

    bbb['cum_runs_after'] = bbb.groupby(['match_id', 'innings'])['total_runs'].cumsum()
    bbb['cum_runs_before'] = bbb['cum_runs_after'] - bbb['total_runs']
    bbb['cum_wkts_after'] = bbb.groupby(['match_id', 'innings'])['is_wicket'].cumsum()
    bbb['cum_wkts_before'] = bbb['cum_wkts_after'] - bbb['is_wicket'].astype(int)
    bbb['legal_balls_after'] = bbb.groupby(['match_id', 'innings'])['is_legal'].cumsum()
    bbb['legal_balls_before'] = bbb['legal_balls_after'] - bbb['is_legal'].astype(int)

    inn1_totals = bbb[bbb['innings'] == 1].groupby('match_id')['total_runs'].sum().rename('inn1_total')
    bbb = bbb.merge(inn1_totals, on='match_id', how='left')
    bbb['target'] = np.where(bbb['revised_target'].notna() & (bbb['revised_target'] > 0), bbb['revised_target'], bbb['inn1_total'] + 1)
    bbb['max_overs'] = np.where(
        bbb['innings'] == 1,
        np.where(bbb['first_inn_revised_overs'].notna() & (bbb['first_inn_revised_overs'] > 0), bbb['first_inn_revised_overs'], 20),
        np.where(bbb['second_inn_revised_overs'].notna() & (bbb['second_inn_revised_overs'] > 0), bbb['second_inn_revised_overs'], 20)
    )
    bbb['balls_remaining'] = np.maximum(1, bbb['max_overs'] * 6 - bbb['legal_balls_before'])

    venue_totals = bbb[bbb['innings'] == 1].groupby(['venue_id', 'match_id'])['total_runs'].sum().reset_index()
    venue_par = venue_totals.groupby('venue_id')['total_runs'].agg(['count', 'mean']).reset_index()
    global_par = venue_totals['total_runs'].mean()
    venue_par['venue_par_score'] = (venue_par['count'] * venue_par['mean'] + 5 * global_par) / (venue_par['count'] + 5)
    bbb = bbb.merge(venue_par[['venue_id', 'venue_par_score']], on='venue_id', how='left')
    bbb['venue_par_score'] = bbb['venue_par_score'].fillna(global_par)
    bbb['venue_par_rpo'] = bbb['venue_par_score'] / 20.0
    bbb['global_par'] = global_par

    bbb['opp_bowl_weight'] = bbb['bowling_team_id'].map(get_opp_weight)
    bbb['opp_bat_weight'] = bbb['batting_team_id'].map(get_opp_weight)

    player_lookup = mapping.groupby('player_id')['player_name'].first().to_dict()
    return bbb, player_lookup
