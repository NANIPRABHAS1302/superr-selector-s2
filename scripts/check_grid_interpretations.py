import sys
sys.path.insert(0, ".")
import pandas as pd
from src.superr_selector.bayesian_reliability import HierarchicalBayesReliability

b_cv = pd.read_csv("data/processed/batting_contextual_value.csv", low_memory=False)

# Interpretation A: EB on all deliveries, filter by count of balls with P >= p_cut
eb_bat = HierarchicalBayesReliability(min_qualified_balls=20)
bat_post = eb_bat.fit_predict(b_cv, "pressure_weighted_batting_val", "canonical_striker_id", "canonical_striker_name")

prim_ids = [6396, 1699, 6281, 4260, 1318, 5039, 7897, 4708, 6726, 143]

print("=== Interpretation A: EB on all balls, filter by HP balls at cutoffs ===")
for p_cut in [0.55, 0.60, 0.65]:
    b_cv["hp_temp"] = b_cv["batting_pressure"] >= p_cut
    p_hp = b_cv.groupby("canonical_striker_id").agg(hp_balls=("hp_temp", "sum"), n_m=("match_id", "nunique")).reset_index()
    m = pd.merge(bat_post, p_hp, left_on="player_id", right_on="canonical_striker_id")
    for e in [60, 90, 120, 150]:
        sub_qual = m[(m["hp_balls"] >= e) & (m["n_m"] >= 5)]
        q = sub_qual.sort_values("posterior_mean", ascending=False).head(10)
        pids = q["player_id"].tolist()
        overlap = set(pids) & set(prim_ids)
        jaccard = len(overlap) / len(set(pids) | set(prim_ids))
        print(f"P={p_cut:.2f}, E={e:3d}: Qual={len(sub_qual):3d}, Jaccard={jaccard:.4f}, Overlap={len(overlap)}/10")

print("\n=== Interpretation B: EB fitted ONLY on subset with P >= p_cut ===")
for p_cut in [0.55, 0.60, 0.65]:
    sub = b_cv[b_cv["batting_pressure"] >= p_cut].copy()
    eb = HierarchicalBayesReliability(min_qualified_balls=20)
    post = eb.fit_predict(sub, "pressure_weighted_batting_val", "canonical_striker_id", "canonical_striker_name")
    p_hp = sub.groupby("canonical_striker_id").agg(hp_balls=("match_id", "count"), n_m=("match_id", "nunique")).reset_index()
    m = pd.merge(post, p_hp, left_on="player_id", right_on="canonical_striker_id")
    for e in [60, 90, 120, 150]:
        sub_qual = m[(m["hp_balls"] >= e) & (m["n_m"] >= 5)]
        q = sub_qual.sort_values("posterior_mean", ascending=False).head(10)
        pids = q["player_id"].tolist()
        overlap = set(pids) & set(prim_ids)
        jaccard = len(overlap) / len(set(pids) | set(prim_ids))
        print(f"P={p_cut:.2f}, E={e:3d}: Qual={len(sub_qual):3d}, Jaccard={jaccard:.4f}, Overlap={len(overlap)}/10")
