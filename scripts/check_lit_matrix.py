import pandas as pd

lit = pd.read_csv("docs/research/literature_matrix.csv")
for idx, r in lit.iterrows():
    print(f"[{idx+1}] {r['authors']} ({r['year']})")
    print(f"    Title: {r['paper_title']}")
    print(f"    Venue: {r['journal_or_venue']}")
    print(f"    DOI/URL: {r['doi_or_url']}")
