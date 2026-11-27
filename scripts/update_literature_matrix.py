import pandas as pd

existing_df = pd.read_csv("docs/research/backup_phase7/literature_matrix.csv")

new_rows = [
    {
        "paper_title": "Sports Analytics: A Guide for Coaches, Managers, and Other Decision Makers",
        "authors": "Benjamin C. Alamar",
        "year": 2013,
        "journal_or_venue": "Columbia University Press",
        "doi_or_url": "https://doi.org/10.7312/alam16292",
        "theme": "Sports Analytics Frameworks",
        "research_objective": "Establish foundational principles for sports analytics and decision support.",
        "methodology": "Applied management frameworks, contextual valuation architectures, and objective performance metrics.",
        "key_findings": "Raw counting statistics fail to inform optimal decision-making without adjusting for situational leverage and uncertainty.",
        "limitations": "Conceptual framework; does not provide sport-specific ball-by-ball models for cricket.",
        "relevance_to_superr_selector": "Informs the overarching architecture of SupeRR Selector: separating noise from signal to provide actionable selector decision support."
    },
    {
        "paper_title": "Pitching Statistics, Talent and Luck, and the Best Strikeout Seasons of All-Time",
        "authors": "Jim Albert",
        "year": 2006,
        "journal_or_venue": "Journal of Quantitative Analysis in Sports",
        "doi_or_url": "https://doi.org/10.2202/1559-0410.1014",
        "theme": "Bayesian Talent-Luck Decomposition",
        "research_objective": "Separate observable sports performance into underlying talent versus random luck in baseball pitching.",
        "methodology": "Empirical Bayes hierarchical models and beta-binomial distributions to shrink observed rates toward population means.",
        "key_findings": "Observed extreme performances are heavily contaminated by binomial variance; partial pooling isolates true talent distribution.",
        "limitations": "Assumes exchangeable Bernoulli/binomial trials; does not model continuous state pressure.",
        "relevance_to_superr_selector": "Methodological precedent for using Empirical Bayes shrinkage to isolate true player reliability from sample variance."
    },
    {
        "paper_title": "Predicting the match outcome in one day international cricket matches, while the game is in progress",
        "authors": "Michael Bailey, Stephen R. Clarke",
        "year": 2006,
        "journal_or_venue": "Journal of Sports Science and Medicine",
        "doi_or_url": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3861752/",
        "theme": "In-Play Match Outcome Prediction",
        "research_objective": "Predict live match outcomes dynamically in ODI cricket as balls progress.",
        "methodology": "Multiple linear regression models dynamically updating projected run totals combined with Duckworth-Lewis resource consumption.",
        "key_findings": "Dynamic run projections accurately capture match state; in-play betting markets exhibit systematic overreaction to short-term events.",
        "limitations": "Evaluated at over-by-over intervals rather than continuous ball-by-ball; restricted to ODI cricket.",
        "relevance_to_superr_selector": "Early validation of using resource-based projected totals to benchmark in-game situational expectations."
    },
    {
        "paper_title": "Bayesian Data Analysis (3rd ed.)",
        "authors": "Andrew Gelman, John B. Carlin, Hal S. Stern, David B. Dunson, Aki Vehtari, Donald B. Rubin",
        "year": 2013,
        "journal_or_venue": "Chapman and Hall/CRC",
        "doi_or_url": "https://doi.org/10.1201/b16018",
        "theme": "Hierarchical Bayesian Theory",
        "research_objective": "Comprehensive mathematical theory and applied methodology of Bayesian modeling and hierarchical analysis.",
        "methodology": "Normal-Normal hierarchical models, shrinkage estimation, partial pooling, and Markov Chain Monte Carlo inference.",
        "key_findings": "Partial pooling via empirical or fully Bayesian estimation strictly minimizes total group mean squared error under heterogeneity.",
        "limitations": "General mathematical text; application to sports requires custom likelihood and variance derivation.",
        "relevance_to_superr_selector": "Provides the formal statistical theory underpinning our Normal-Normal empirical Bayes model and reliability index formulation."
    },
    {
        "paper_title": "Introducing PECOTA",
        "authors": "Nate Silver",
        "year": 2003,
        "journal_or_venue": "Baseball Prospectus 2003 (Brassey's)",
        "doi_or_url": "N/A",
        "theme": "Player Projection and Uncertainty Quantification",
        "research_objective": "Forecast player performance distributions, aging curves, and downside collapse risks in Major League Baseball.",
        "methodology": "Nearest-neighbor similarity scoring, empirical distribution sampling, and probabilistic forecast intervals.",
        "key_findings": "Evaluating players solely on central point estimates severely misjudges risk; quantifying downside percentiles is critical for decision makers.",
        "limitations": "Proprietary heuristic algorithm; baseball-specific metric inputs (OBP, SLG).",
        "relevance_to_superr_selector": "Direct conceptual inspiration for SupeRR Selector's Conservative Lower Bound (L_i) and multi-dimensional decision matrix."
    },
    {
        "paper_title": "Optimal batting orders in one-day cricket",
        "authors": "Tim B. Swartz, Paramjit S. Gill, David Beaudoin, Basil M. de Silva",
        "year": 2006,
        "journal_or_venue": "Computers & Operations Research",
        "doi_or_url": "https://doi.org/10.1016/j.cor.2004.09.031",
        "theme": "Batting Lineup Optimization",
        "research_objective": "Determine the optimal batting order for a cricket team in limited-overs matches.",
        "methodology": "Simulated match play based on empirical transition probabilities and individual player scoring distributions.",
        "key_findings": "Optimizing batting orders according to player scoring and survival characteristics yields a measurable run advantage per match.",
        "limitations": "Static transition probabilities; does not incorporate continuous bowler-batter matchups or venue par normalization.",
        "relevance_to_superr_selector": "Demonstrates the practical utility of ball-level probabilistic modeling for strategic cricket decision-making."
    }
]

combined_df = pd.concat([existing_df, pd.DataFrame(new_rows)], ignore_index=True)
combined_df.to_csv("docs/research/literature_matrix.csv", index=False)
print(f"Successfully wrote literature_matrix.csv with {len(combined_df)} records.")
