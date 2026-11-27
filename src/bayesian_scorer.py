import numpy as np
import pandas as pd
from src.config import BAYES_PRIOR_K, MIN_HP_BALLS, MIN_HP_MATCHES, MIN_OPP_WEIGHT, OUT_TABLES, OUT_SYNTH

def zscore(s):
    return (s - s.mean()) / s.std()

def score_players(bbb, player_lookup):
    global_par = bbb['global_par'].iloc[0]
    bbb['innings_std'] = np.minimum(2, bbb['innings'])

    over_context = bbb[bbb['batter_ball']].groupby(['match_format', 'innings_std', 'overid']).agg(
        exp_bat_runs=('runs', 'mean'),
        exp_bat_wkt=('batter_wicket', 'mean')
    ).reset_index()

    bowl_context = bbb.groupby(['match_format', 'innings_std', 'overid']).agg(
        exp_bowl_runs=('bowler_runs', 'mean'),
        exp_bowl_wkt=('bowler_wicket', 'mean')
    ).reset_index()

    bbb = bbb.merge(over_context, on=['match_format', 'innings_std', 'overid'], how='left')
    bbb = bbb.merge(bowl_context, on=['match_format', 'innings_std', 'overid'], how='left')

    bbb['venue_scale'] = bbb['venue_par_score'] / global_par
    bbb['exp_bat_runs_adj'] = bbb['exp_bat_runs'] * bbb['venue_scale']
    bbb['exp_bowl_runs_adj'] = bbb['exp_bowl_runs'] * bbb['venue_scale']

    bbb['wkt_value_bat'] = np.where(bbb['phase'] == 'Death', 14.0, 18.5)
    bbb['wkt_value_bowl'] = np.where(bbb['phase'] == 'Death', 15.5, 19.5)

    bbb['bat_raa_ball'] = (bbb['runs'] - bbb['exp_bat_runs_adj']) - bbb['wkt_value_bat'] * (bbb['batter_wicket'].astype(float) - bbb['exp_bat_wkt'])
    bbb['bowl_raa_ball'] = (bbb['exp_bowl_runs_adj'] - bbb['bowler_runs']) + bbb['wkt_value_bowl'] * (bbb['bowler_wicket'].astype(float) - bbb['exp_bowl_wkt'])

    bbb['bat_w_raa'] = bbb['bat_raa_ball'] * bbb['opp_bowl_weight']
    bbb['bowl_w_raa'] = bbb['bowl_raa_ball'] * bbb['opp_bat_weight']

    # Batters
    bat_df = bbb[bbb['batter_ball']].copy()
    bat_df['player_name'] = bat_df['striker_id'].map(player_lookup).fillna(bat_df['striker_name'])

    bat_hp = bat_df[bat_df['is_high_pressure']].groupby(['striker_id', 'player_name']).agg(
        hp_matches=('match_id', 'nunique'),
        hp_balls=('batter_ball', 'count'),
        hp_runs=('runs', 'sum'),
        hp_wkts=('batter_wicket', 'sum'),
        hp_fours=('is_four', 'sum'),
        hp_sixes=('is_six', 'sum'),
        hp_dots=('runs', lambda s: (s == 0).sum()),
        hp_w_raa_mean=('bat_w_raa', 'mean'),
        avg_opp_weight=('opp_bowl_weight', 'mean')
    ).reset_index()

    bat_base = bat_df[~bat_df['is_high_pressure']].groupby('striker_id').agg(
        base_balls=('batter_ball', 'count'),
        base_runs=('runs', 'sum'),
        base_wkts=('batter_wicket', 'sum'),
        base_w_raa_mean=('bat_w_raa', 'mean')
    ).reset_index()

    bat_match_hp = bat_df[bat_df['is_high_pressure']].groupby(['striker_id', 'match_id']).agg(
        m_balls=('batter_ball', 'count'),
        m_w_raa=('bat_w_raa', 'sum')
    ).reset_index()

    bat_cons = bat_match_hp[bat_match_hp['m_balls'] >= 5].groupby('striker_id').agg(
        qual_hp_innings=('match_id', 'count'),
        pos_impact_rate=('m_w_raa', lambda s: (s > 0).mean())
    ).reset_index()

    bat_all = bat_hp.merge(bat_base, on='striker_id', how='left').merge(bat_cons, on='striker_id', how='left')
    bat_all['hp_sr'] = (bat_all['hp_runs'] / bat_all['hp_balls']) * 100.0
    bat_all['base_sr'] = (bat_all['base_runs'] / bat_all['base_balls']) * 100.0
    bat_all['hp_avg'] = bat_all['hp_runs'] / np.maximum(1, bat_all['hp_wkts'])
    bat_all['hp_boundary_pct'] = ((bat_all['hp_fours'] + bat_all['hp_sixes']) / bat_all['hp_balls']) * 100.0

    bat_all['eb_hp_w_raa_100'] = ((bat_all['hp_balls'] * bat_all['hp_w_raa_mean']) / (bat_all['hp_balls'] + BAYES_PRIOR_K)) * 100.0
    bat_all['eb_base_w_raa_100'] = ((bat_all['base_balls'] * bat_all['base_w_raa_mean']) / (bat_all['base_balls'] + BAYES_PRIOR_K)) * 100.0
    bat_all['pressure_delta_100'] = bat_all['eb_hp_w_raa_100'] - bat_all['eb_base_w_raa_100']

    el_bat = bat_all[(bat_all['hp_balls'] >= MIN_HP_BALLS) & (bat_all['hp_matches'] >= MIN_HP_MATCHES) & (bat_all['avg_opp_weight'] >= MIN_OPP_WEIGHT)].copy()
    el_bat['pri_score'] = 0.55 * zscore(el_bat['eb_hp_w_raa_100']) + 0.25 * zscore(el_bat['pos_impact_rate']) + 0.20 * zscore(el_bat['pressure_delta_100'])
    el_bat['pri_100'] = 50 + 15 * el_bat['pri_score']
    el_bat = el_bat.sort_values('pri_100', ascending=False).reset_index(drop=True)
    el_bat['rank'] = el_bat.index + 1

    # Bowlers
    bbb['bowler_canonical'] = bbb['bowler_id'].map(player_lookup).fillna(bbb['bowler_name'])
    bowl_hp = bbb[bbb['is_high_pressure']].groupby(['bowler_id', 'bowler_canonical']).agg(
        hp_matches=('match_id', 'nunique'),
        hp_deliv=('match_id', 'count'),
        hp_legal_balls=('bowler_ball', 'sum'),
        hp_runs=('bowler_runs', 'sum'),
        hp_wkts=('bowler_wicket', 'sum'),
        hp_dots=('bowler_runs', lambda s: (s == 0).sum()),
        hp_w_raa_mean=('bowl_w_raa', 'mean'),
        avg_opp_weight=('opp_bat_weight', 'mean')
    ).reset_index().rename(columns={'bowler_canonical': 'player_name'})

    bowl_base = bbb[~bbb['is_high_pressure']].groupby('bowler_id').agg(
        base_deliv=('match_id', 'count'),
        base_legal_balls=('bowler_ball', 'sum'),
        base_runs=('bowler_runs', 'sum'),
        base_wkts=('bowler_wicket', 'sum'),
        base_w_raa_mean=('bowl_w_raa', 'mean')
    ).reset_index()

    bowl_match_hp = bbb[bbb['is_high_pressure']].groupby(['bowler_id', 'match_id']).agg(
        m_balls=('bowler_ball', 'sum'),
        m_w_raa=('bowl_w_raa', 'sum')
    ).reset_index()

    bowl_cons = bowl_match_hp[bowl_match_hp['m_balls'] >= 6].groupby('bowler_id').agg(
        qual_hp_spells=('match_id', 'count'),
        pos_impact_rate=('m_w_raa', lambda s: (s > 0).mean())
    ).reset_index()

    bowl_all = bowl_hp.merge(bowl_base, on='bowler_id', how='left').merge(bowl_cons, on='bowler_id', how='left')
    bowl_all['hp_econ'] = (bowl_all['hp_runs'] * 6.0) / np.maximum(1, bowl_all['hp_legal_balls'])
    bowl_all['base_econ'] = (bowl_all['base_runs'] * 6.0) / np.maximum(1, bowl_all['base_legal_balls'])
    bowl_all['hp_dot_pct'] = (bowl_all['hp_dots'] / bowl_all['hp_deliv']) * 100.0

    bowl_all['eb_hp_w_raa_24'] = ((bowl_all['hp_deliv'] * bowl_all['hp_w_raa_mean']) / (bowl_all['hp_deliv'] + BAYES_PRIOR_K)) * 24.0
    bowl_all['eb_base_w_raa_24'] = ((bowl_all['base_deliv'] * bowl_all['base_w_raa_mean']) / (bowl_all['base_deliv'] + BAYES_PRIOR_K)) * 24.0
    bowl_all['pressure_delta_24'] = bowl_all['eb_hp_w_raa_24'] - bowl_all['eb_base_w_raa_24']

    el_bowl = bowl_all[(bowl_all['hp_legal_balls'] >= MIN_HP_BALLS) & (bowl_all['hp_matches'] >= MIN_HP_MATCHES) & (bowl_all['avg_opp_weight'] >= MIN_OPP_WEIGHT)].copy()
    el_bowl['pri_score'] = 0.55 * zscore(el_bowl['eb_hp_w_raa_24']) + 0.25 * zscore(el_bowl['pos_impact_rate']) + 0.20 * zscore(el_bowl['pressure_delta_24'])
    el_bowl['pri_100'] = 50 + 15 * el_bowl['pri_score']
    el_bowl = el_bowl.sort_values('pri_100', ascending=False).reset_index(drop=True)
    el_bowl['rank'] = el_bowl.index + 1

    el_bat.head(10).to_csv(OUT_TABLES / "top10_batters_pressure.csv", index=False)
    el_bowl.head(10).to_csv(OUT_TABLES / "top10_bowlers_pressure.csv", index=False)
    el_bat.to_csv(OUT_TABLES / "all_qualified_batters.csv", index=False)
    el_bowl.to_csv(OUT_TABLES / "all_qualified_bowlers.csv", index=False)

    synth = pd.concat([
        el_bat.head(15)[['rank', 'player_name', 'hp_matches', 'pri_100']].assign(role='Batter'),
        el_bowl.head(15)[['rank', 'player_name', 'hp_matches', 'pri_100']].assign(role='Bowler')
    ])
    synth.to_csv(OUT_SYNTH, index=False)
    return el_bat, el_bowl
