import pandas as pd

df_lit = pd.read_csv("docs/research/literature_matrix.csv")
print(f"Total entries in literature_matrix.csv: {len(df_lit)}")
for i, r in df_lit.iterrows():
    print(f"{i+1}. {r['authors']} ({r['year']}) | {r['paper_title']} | {r['journal_or_venue']} | DOI: {r['doi_or_url']}")

with open("docs/research/references.md", "r", encoding="utf-8") as f:
    refs = f.read().splitlines()

print("\n--- references.md entries ---")
ref_items = [line for line in refs if line and line[0].isdigit() and "." in line[:4]]
print(f"Total entries in references.md: {len(ref_items)}")
for r in ref_items:
    print(r)
