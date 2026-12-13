# FIFA World Cup 2026 Data Science Notebooks

## Project summary

I analyze the FIFA World Cup 2026 dataset through a reproducible sequence of
notebooks covering data quality, tournament and team performance, players and
context, statistical tests, machine learning, and tournament simulation. I save
the charts, fitted models, and executed notebook outputs so I can inspect and
rerun the work.

## Approach

I deliberately split the analysis into multiple focused notebooks because the
data was large and I wanted to exhaust everything that can be found in it,
rather than skim the surface. I keep data auditing separate from exploratory
analysis so that quality problems are visible before I interpret results. I
then separate tournament/team questions from player/context questions, use a
dedicated notebook for statistical tests, isolate predictive modeling from the
final simulation, and finish by consolidating findings and limitations.

## Dataset citation

Islam, MD Mominul (2026). *The FIFA World Cup 2026 Master Dataset: A Normalized
3NF Relational Benchmark of the Expanded 48-Team International Football
Tournament*. Research Square preprint. DOI:
10.21203/rs.3.rs-10487060/v1. Under review at Scientific Data.

## Project structure

```text
app.py                   Interactive Streamlit dashboard
data/                    CSV datasets and SQLite database
notebooks/               Ordered Jupyter analysis notebooks
src/                     Shared loading helpers and notebook builders
outputs/figures/         Saved charts
outputs/tables/          Saved analysis tables
outputs/models/          Saved fitted models
requirements.txt         Python dependencies
```

## Notebook guide

| Notebook | What I cover |
|---|---|
| `01_data_audit.ipynb` | I inventory files and validate missingness, duplicates, ranges, match/event totals, lineups, group qualification, possession, names, market values, and xG. |
| `02_eda_tournament_and_teams.ipynb` | I explore stages, goals, group standings, upsets, knockout paths, team profiles, and tournament visuals. |
| `03_eda_players_and_context.ipynb` | I examine player output, goalkeepers, squad context, clubs, venues, altitude, referees, rest, and confederations. |
| `04_statistical_tests.ipynb` | I test host/home effects, Elo/rank/value associations, possession, xG, referees, altitude, and group-versus-knockout scoring. |
| `05_ml_match_outcome.ipynb` | I compare leakage-aware match classifiers with simple baselines using cross-validation and a group-stage/knockout split. |
| `06_ml_goals_clustering_anomalies.ipynb` | I compare goal models with xG, cluster player/team styles, screen anomalies, and explain notebook 05's selected classifier. |
| `07_tournament_simulation_and_insights.ipynb` | I simulate title odds from pre-tournament Elo and consolidate findings, data-quality issues, limitations, and next steps. |

## Key Findings

1. I audited 48 teams in 12 groups and 104 matches. Several player-stat totals
   (goals, own goals, assists, and cards) agree with event totals.
2. I found possession totals outside 99-101% in 24 matches; some totals are as
   low as 81%, which limits possession-based comparisons.
3. I found player shot and shots-on-target fields that are entirely empty, so I
   excluded them rather than treating missing values as zero.
4. My audit flagged seven short or potentially truncated player names, two
   repeated name strings across distinct player IDs, and 61 market values beyond
   a 3xIQR screen.
5. Match-level xG and goals correlate strongly (r about 0.81), but average xG is
   about 0.29 lower than goals per match in this dataset.
6. My statistical tests found associations between results and Elo, FIFA rank,
   and squad value. They did not establish a host-team points advantage,
   altitude effect, referee-card difference, or group/knockout scoring
   difference at conventional significance levels.
7. My tested match classifiers did not outperform the simple Elo and
   market-value baselines. With only 32 knockout holdout matches, small
   differences are especially uncertain.
8. In grouped validation, raw xG predicted goals better than either Poisson
   recalibration; the Poisson models added no reliable predictive value.
9. My player clustering selected two groups, but one contained only seven
   eligible players and was distinguished mainly by higher card rates.
10. In 10,000 Elo-only simulations, Argentina ranked first for title odds
    (19.1%) and Spain second (15.4%); France ranked third and England fourth.
    All four recorded semi-finalists were in the simulated top eight. Spain's
    recorded win was not a surprise to this model, but one tournament cannot
    establish calibration.

## Limitations

- I cannot independently verify that the supplied scores, squads, player
  statistics, market values, or Elo ratings represent official 2026 records;
  the data may be synthetic or forecast data.
- The dataset contains only 104 matches. My tests and models are exploratory,
  and I cannot infer stable tournament-wide laws or reliable future
  probabilities from one tournament.
- I preserve and report missing or inconsistent values. In particular, empty
  shot fields and 24 possession discrepancies constrain the player and
  team-style analyses.
- Market values are estimates with unverified sources and units; my outlier
  screen is not evidence that a value is wrong.
- Seven names look short or truncated. I join on stable IDs, never player
  names, and do not silently repair them.
- My Elo simulation assumes a 24% draw rate, simplified simulated goal
  tie-breaks, a fair 50/50 resolution of knockout draws, and a global Elo-seeded
  bracket because official third-place slotting is absent. Those probabilities
  are illustrative rather than calibrated forecasts.
- The observational data cannot explain injuries, tactics, motivation, or
  establish causal home, altitude, referee, possession, or rest effects.

## How I run the notebooks

1. I use Python 3.10 or later.
2. I install dependencies with `python -m pip install -r requirements.txt`.
3. I run notebooks 01 through 07 in numerical order, restarting and running
   every cell in each notebook.
4. I can execute all notebooks from the project root with:

   ```powershell
   jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
   ```

## How I run the dashboard

I present the same analysis interactively in the Streamlit dashboard; its
figures and model/simulation summaries reuse the notebook outputs rather than
introducing new findings. From the project root, I run:

```powershell
streamlit run app.py
```
