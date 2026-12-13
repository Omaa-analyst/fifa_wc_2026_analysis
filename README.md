# FIFA World Cup 2026 Data Science Notebooks

## Project summary

I analyze the FIFA World Cup 2026 dataset with a reproducible workflow covering
data quality, tournament and team performance, players and context, statistical
tests, machine learning, and tournament simulation. I keep notebook results and
figures so the analysis can be inspected and rerun.

## Approach

I deliberately split the analysis into multiple focused notebooks because the
data was large and I wanted to exhaust everything that can be found in it,
rather than skim the surface. Notebook 01 audits the files and their
cross-table consistency. Notebooks 02 and 03 separate tournament/team analysis
from player and context analysis so each set of questions can be explored in
depth. Notebook 04 tests the main statistical relationships and reports
uncertainty. Notebooks 05 and 06 separate match prediction from goals, clusters,
anomalies, and model explanations. Notebook 07 simulates the tournament and
brings the findings and limitations together.

## Dataset citation

Islam, MD Mominul (2026). *The FIFA World Cup 2026 Master Dataset: A Normalized
3NF Relational Benchmark of the Expanded 48-Team International Football
Tournament*. Research Square preprint. DOI:
10.21203/rs.3.rs-10487060/v1. Under review at Scientific Data.

## Project structure

```text
data/                    CSV datasets and SQLite database
notebooks/               Ordered Jupyter analysis notebooks
src/                     Shared loading, join, and plotting helpers
outputs/figures/         Saved charts
outputs/tables/           Saved analysis tables
outputs/models/           Saved fitted models
requirements.txt          Python dependencies
```

## Key findings

I will summarize the key findings after running and reviewing all analysis
notebooks.

## Data quality notes and limitations

- I treat dataset values as recorded values, not independently verified
  real-world tournament facts; the data may be synthetic or forecast data.
- My analyses join related tables on stable identifiers rather than names.
- Small samples, a single tournament, and outcomes affected by extra time or
  shootouts limit how confidently I can generalize results.
- I document missingness and inconsistencies rather than silently correcting
  them.

## How I run the notebooks

1. I use Python 3.10 or later.
2. I install dependencies with `python -m pip install -r requirements.txt`.
3. I run notebooks 01 through 07 in numerical order, restarting and running
   every cell in each notebook.
4. I can execute all notebooks from the project root with:

   ```powershell
   jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
   ```
