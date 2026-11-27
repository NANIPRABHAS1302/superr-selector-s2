import pandas as pd
df = pd.read_csv("docs/research/evidence_traceability_matrix.csv")
print("Columns:", df.columns.tolist())
print("Total rows:", len(df))
for i, r in df.iterrows():
    print(f"[{i+1}] {r['manuscript_section']} | {r['claim_or_metric'][:40]} | {r['source_code_or_file']} | {r['validation_status']}")
