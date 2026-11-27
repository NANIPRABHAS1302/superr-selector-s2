import numpy as np
import scipy.special as sp
from src.config import HIGH_PRESSURE_THRESHOLD

def compute_pressure_index(bbb):
    bbb['phase'] = np.where(
        bbb['innings'] >= 3, 'Death',
        np.where(bbb['overid'] <= 6, 'Powerplay',
                 np.where(bbb['overid'] <= 15, 'Middle', 'Death'))
    )
    bbb['wkt_int'] = bbb['is_wicket'].astype(int)
    bbb['recent_wkts_18b'] = (
        bbb.groupby(['match_id', 'innings'])['wkt_int']
        .transform(lambda s: s.shift(1).fillna(0).rolling(18, min_periods=1).sum())
    )
    bbb['crr'] = np.where(bbb['legal_balls_before'] > 0, (bbb['cum_runs_before'] * 6.0) / bbb['legal_balls_before'], bbb['venue_par_rpo'])
    bbb['runs_needed'] = np.maximum(0, bbb['target'] - bbb['cum_runs_before'])
    bbb['rrr'] = np.where(bbb['innings'] == 2, (bbb['runs_needed'] * 6.0) / bbb['balls_remaining'], np.nan)
    bbb['exp_wkts_lost'] = (bbb['legal_balls_before'] / 120.0) * 6.0
    bbb['wkt_stress'] = sp.expit(0.85 * (bbb['cum_wkts_before'] - bbb['exp_wkts_lost']) + 0.65 * bbb['recent_wkts_18b'])
    bbb['stage_leverage'] = 0.25 + 0.75 * ((120.0 - np.minimum(120.0, bbb['balls_remaining'])) / 120.0) ** 1.35
    bbb['rpo_deficit_inn1'] = sp.expit(0.45 * (bbb['venue_par_rpo'] - bbb['crr']))
    bbb['pi_inn1'] = 0.42 * bbb['wkt_stress'] + 0.28 * bbb['rpo_deficit_inn1'] + 0.30 * bbb['stage_leverage']

    bbb['rrr_ratio'] = bbb['rrr'] / bbb['venue_par_rpo']
    bbb['rrr_stress'] = sp.expit(2.2 * (bbb['rrr_ratio'] - 0.95)) * np.where(bbb['rrr'] > 24.0, 0.65, 1.0)
    bbb['close_contest_bonus'] = np.where(
        (bbb['innings'] == 2) & (bbb['balls_remaining'] <= 36) & (bbb['rrr'] >= 8.0) & (bbb['rrr'] <= 16.5) & (bbb['cum_wkts_before'] <= 8),
        0.18, 0.0
    )
    bbb['pi_inn2'] = np.clip(0.40 * bbb['rrr_stress'] + 0.28 * bbb['wkt_stress'] + 0.22 * bbb['stage_leverage'] + bbb['close_contest_bonus'], 0.0, 1.0)
    bbb['pressure_index'] = np.where(bbb['innings'] >= 3, 1.0, np.where(bbb['innings'] == 1, bbb['pi_inn1'], bbb['pi_inn2']))
    bbb['pressure_index'] = np.clip(bbb['pressure_index'] + np.where(bbb['knock_out'] == 1, 0.06, 0.0), 0.0, 1.0)
    bbb['is_high_pressure'] = bbb['pressure_index'] >= HIGH_PRESSURE_THRESHOLD
    return bbb
