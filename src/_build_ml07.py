import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(text):
    cells.append({
        "cell_type": "markdown",
        "id": f"cell-{len(cells):03d}",
        "metadata": {},
        "source": text.splitlines(True),
    })


def code(text):
    cells.append({
        "cell_type": "code",
        "id": f"cell-{len(cells):03d}",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(True),
    })


md("""# 07 - Tournament simulation and final insights

**Purpose.** Simulate the full 48-team tournament using only pre-tournament Elo ratings and the supplied real group assignments, then consolidate the project's evidence, limitations, and next steps.

**Inputs.** `data/teams.csv` and its `elo_rating` and `group_letter` fields drive every simulated probability. Actual match results are loaded only after simulations are complete, solely to compare the simulation with the recorded tournament. Notebooks 01-06 provide the evidence summarized in Part 2.

**Questions answered.** What are each team's chances of reaching every knockout stage and winning? How sensitive are the odds to Monte Carlo sampling? Where did the actual champion, runner-up, and semi-finalists rank? What are the project's most important findings and limitations?

**Assumptions.** Elo logistic ratings split decisive outcomes; a fixed assumed draw rate is added because the dataset contains no independent multi-tournament draw-rate calibration. Group qualification uses simulated points, goal difference, and goals scored. The official third-place bracket slotting is not present, so qualified teams are Elo-seeded into a standard 32-team bracket. These are exploratory odds, not calibrated forecasts.""")

md("""## Part 1 - Elo-only tournament simulation

We first load only team IDs, real group assignments, and pre-tournament Elo. No match result table is loaded or used to estimate probabilities. We validate the expected 48 teams in 12 groups of four before simulating.""")
code("""from pathlib import Path
import itertools
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from src.data_utils import FIGURES_DIR, label_axes, load_csv, prepare_output_dirs

SEED = 20261213
N_SIMULATIONS = 10_000
rng = np.random.default_rng(SEED)
prepare_output_dirs()

teams = load_csv("teams.csv").copy()
teams["elo_rating"] = pd.to_numeric(teams["elo_rating"], errors="coerce")
if teams["team_id"].duplicated().any() or teams["group_letter"].isna().any():
    raise ValueError("Team IDs must be unique and every team must have a group assignment.")
if teams["elo_rating"].isna().any() or not np.isfinite(teams["elo_rating"]).all():
    raise ValueError("Every team needs a finite pre-tournament Elo rating.")
teams = teams.sort_values(["group_letter", "team_id"]).reset_index(drop=True)
group_sizes = teams.groupby("group_letter").size().sort_index()
if len(teams) != 48 or len(group_sizes) != 12 or not group_sizes.eq(4).all():
    raise ValueError("Expected 48 teams assigned to 12 groups of four.")

team_ids = teams["team_id"].to_numpy()
elo = teams["elo_rating"].to_numpy(dtype=float)
team_index = {team_id: i for i, team_id in enumerate(team_ids)}
group_indices = {
    group: teams.index[teams["group_letter"].eq(group)].tolist()
    for group in group_sizes.index
}
group_pairings = {
    group: list(itertools.combinations(indices, 2))
    for group, indices in group_indices.items()
}
display(pd.DataFrame({
    "group": group_sizes.index,
    "teams": group_sizes.values,
}).set_index("group"))
print(f"Loaded {len(teams)} teams and {len(group_indices)} groups from teams.csv.")
""")
md("""### Takeaway

The simulation inputs are the 48 pre-tournament team ratings and the 12 supplied groups. This setup validates tournament structure without inspecting any scorelines.""")

md("""### Elo-to-outcome formula and draw assumptions

For teams *i* and *j*, let `d = Elo_i - Elo_j` and `q = 1 / (1 + 10 ** (-d / 400))`. We interpret `q` as the win share among decisive outcomes. We assume `P(draw) = 0.24` for every pairing, then set `P(i wins) = 0.76q` and `P(j wins) = 0.76(1-q)`. This fixed draw rate is a transparent modeling choice, not estimated from these 104 matches. Group matches can end drawn. Knockout matches use the same regulation-time probabilities; a regulation draw is resolved by a fair 50/50 extra-time/shootout advancement coin flip, with no shootout skill or extra-time advantage modeled.

The simulation is neutral-site: it uses no home advantage, FIFA ranking, squad value, player or venue features, past/current match results, or fitted model from notebooks 01-06.""")
code("""DRAW_PROBABILITY = 0.24
elo_difference = elo[:, None] - elo[None, :]
decisive_win_share = 1 / (1 + 10 ** (-elo_difference / 400))
outcome_probabilities = np.stack([
    (1 - DRAW_PROBABILITY) * decisive_win_share,
    np.full_like(decisive_win_share, DRAW_PROBABILITY),
    (1 - DRAW_PROBABILITY) * (1 - decisive_win_share),
], axis=-1)
if not np.allclose(outcome_probabilities.sum(axis=-1), 1):
    raise ValueError("Elo-derived win/draw/loss probabilities must sum to one.")
if (outcome_probabilities < 0).any():
    raise ValueError("Elo-derived probabilities cannot be negative.")
probability_checks = pd.DataFrame([{
    "pairings_checked": len(teams) ** 2,
    "minimum_probability_sum": outcome_probabilities.sum(axis=-1).min(),
    "maximum_probability_sum": outcome_probabilities.sum(axis=-1).max(),
    "assumed_draw_probability": DRAW_PROBABILITY,
}])
display(probability_checks)
""")
md("""### Takeaway

Every Elo pairing produces valid nonnegative probabilities summing to one. The 24% draw assumption controls the overall draw frequency; Elo determines how the remaining decisive outcomes are split.""")

md("""### Simulated group scores and standings

To apply goal-difference and goals-scored tie-breakers without using observed scores, we generate small scorelines conditional on each simulated win/draw/loss: draws use 0-0 through 3-3; decisive results use a random losing score and 1-, 2-, or 3-goal margin. These scoreline distributions are additional assumptions and are not fitted to tournament results. Ties on points, goal difference, and goals scored are resolved by seeded random lot; fair-play and other unavailable tie-break data are not modeled.""")
code("""def sample_result(team_a, team_b):
    return int(rng.choice(3, p=outcome_probabilities[team_a, team_b]))


def scoreline_for_result(result):
    if result == 1:
        goals = int(rng.choice([0, 1, 2, 3], p=[0.32, 0.48, 0.17, 0.03]))
        return goals, goals
    losing_goals = int(rng.choice([0, 1, 2], p=[0.55, 0.35, 0.10]))
    margin = int(rng.choice([1, 2, 3], p=[0.72, 0.23, 0.05]))
    if result == 0:
        return losing_goals + margin, losing_goals
    return losing_goals, losing_goals + margin


def simulate_group(group):
    standings = {
        team: {"points": 0, "goals_for": 0, "goals_against": 0}
        for team in group_indices[group]
    }
    for team_a, team_b in group_pairings[group]:
        result = sample_result(team_a, team_b)
        goals_a, goals_b = scoreline_for_result(result)
        standings[team_a]["goals_for"] += goals_a
        standings[team_a]["goals_against"] += goals_b
        standings[team_b]["goals_for"] += goals_b
        standings[team_b]["goals_against"] += goals_a
        if result == 0:
            standings[team_a]["points"] += 3
        elif result == 1:
            standings[team_a]["points"] += 1
            standings[team_b]["points"] += 1
        else:
            standings[team_b]["points"] += 3
    lottery = {team: rng.random() for team in standings}
    ranking = sorted(
        standings,
        key=lambda team: (
            standings[team]["points"],
            standings[team]["goals_for"] - standings[team]["goals_against"],
            standings[team]["goals_for"],
            lottery[team],
        ),
        reverse=True,
    )
    return ranking, standings


def knockout_winner(team_a, team_b):
    result = sample_result(team_a, team_b)
    if result == 1:
        return int(rng.choice([team_a, team_b]))
    return team_a if result == 0 else team_b


print("Defined Elo-only match outcomes, simulated scorelines, group standings, and knockout advancement.")
""")
md("""### Takeaway

The simulation awards group points as 3-1-0 and uses only simulated scores for goal-based ranking. The explicit scoreline and lottery assumptions keep unresolved ties from importing real match information.""")

md("""### Simplified Round-of-32 bracket

The source provides no official third-place-team slotting matrix. We therefore take the top two from every simulated group plus the eight best third-place teams, sort all 32 qualifiers by pre-tournament Elo, and assign them to a conventional fixed 32-seed bracket (1 vs 32, 16 vs 17, and so on). This intentionally does not reproduce FIFA's third-place placement rules or avoid all possible same-group rematches. The Round-of-32 and later odds are conditional on this disclosed bracket simplification.""")
code("""R32_SEED_PAIRS = [
    (1, 32), (16, 17), (8, 25), (9, 24),
    (5, 28), (12, 21), (4, 29), (13, 20),
    (6, 27), (11, 22), (3, 30), (14, 19),
    (7, 26), (10, 23), (2, 31), (15, 18),
]
if len(R32_SEED_PAIRS) != 16 or len({seed for pair in R32_SEED_PAIRS for seed in pair}) != 32:
    raise ValueError("Round-of-32 seed pairs must use each seed from 1 to 32 exactly once.")
stage_names = ["Round of 32", "Round of 16", "Quarter-finals", "Semi-finals", "Final", "Title"]
expected_team_counts = np.array([32, 16, 8, 4, 2, 1])
print(f"Prepared a fixed bracket with {len(R32_SEED_PAIRS)} opening-round games.")
""")
md("""### Takeaway

This bracket makes the missing third-place placement assumption concrete and reproducible. It is a modeling convenience rather than an assertion about the official bracket.""")

md("""### Run 10,000 full tournaments

For each replicate, we simulate all six group games in each of 12 groups, qualify 32 teams, then simulate Round of 32, Round of 16, quarter-finals, semi-finals, and the final. We store a Boolean reach indicator for every team and stage; repeated simulations use the fixed seed above.""")
code("""reach_flags = np.zeros((N_SIMULATIONS, len(teams), len(stage_names)), dtype=bool)

for simulation in range(N_SIMULATIONS):
    qualifiers = []
    third_place_candidates = []
    for group in group_indices:
        ranking, group_standings = simulate_group(group)
        qualifiers.extend(ranking[:2])
        third_place_candidates.append((ranking[2], group_standings[ranking[2]]))
    third_place_candidates.sort(
        key=lambda candidate: (
            candidate[1]["points"],
            candidate[1]["goals_for"] - candidate[1]["goals_against"],
            candidate[1]["goals_for"],
            rng.random(),
        ),
        reverse=True,
    )
    qualifiers.extend(team for team, _ in third_place_candidates[:8])
    if len(qualifiers) != 32 or len(set(qualifiers)) != 32:
        raise ValueError("Qualification did not produce 32 unique Round-of-32 teams.")
    reach_flags[simulation, qualifiers, 0] = True

    seeded = sorted(qualifiers, key=lambda team: (-elo[team], team_ids[team]))
    round32_winners = [
        knockout_winner(seeded[seed_a - 1], seeded[seed_b - 1])
        for seed_a, seed_b in R32_SEED_PAIRS
    ]
    reach_flags[simulation, round32_winners, 1] = True
    round16_winners = [
        knockout_winner(round32_winners[i], round32_winners[i + 1])
        for i in range(0, 16, 2)
    ]
    reach_flags[simulation, round16_winners, 2] = True
    quarterfinal_winners = [
        knockout_winner(round16_winners[i], round16_winners[i + 1])
        for i in range(0, 8, 2)
    ]
    reach_flags[simulation, quarterfinal_winners, 3] = True
    semifinal_winners = [
        knockout_winner(quarterfinal_winners[0], quarterfinal_winners[1]),
        knockout_winner(quarterfinal_winners[2], quarterfinal_winners[3]),
    ]
    reach_flags[simulation, semifinal_winners, 4] = True
    champion = knockout_winner(semifinal_winners[0], semifinal_winners[1])
    reach_flags[simulation, champion, 5] = True

print(f"Completed {N_SIMULATIONS:,} seeded tournament simulations.")
""")
md("""### Takeaway

Each replicate contains a full qualification path and knockout champion, with no match-result information entering the simulated probabilities. Group scores and knockout shootout resolution follow only the assumptions documented above.""")

md("""### Reach probabilities for all 48 teams

We average each team's stored stage indicators across all runs. The table reports every team, not only favorites, and sorts by estimated title odds. A stage-reach probability is the share of simulated tournaments in which that team reached the stage.""")
code("""reach_probabilities = reach_flags.mean(axis=0)
team_reach = teams[["team_id", "team_name", "group_letter", "elo_rating"]].copy()
team_reach[stage_names] = reach_probabilities
team_reach = team_reach.sort_values(["Title", "elo_rating"], ascending=[False, False]).reset_index(drop=True)
team_reach["title_rank"] = team_reach["Title"].rank(method="min", ascending=False).astype(int)
tables_dir = ROOT / "outputs" / "tables"
tables_dir.mkdir(parents=True, exist_ok=True)
team_reach.to_csv(tables_dir / "07_simulation_team_odds.csv", index=False)
display(team_reach[["team_name", "group_letter", "elo_rating", "Round of 32", "Round of 16",
                    "Quarter-finals", "Semi-finals", "Final", "Title"]].round(4))
""")
md("""### Takeaway

The table gives the requested stage-by-stage odds for every team. These are conditional on one Elo-only model, a fixed draw assumption, simulated score tie-breakers, and the simplified seeding bracket; they are not calibrated betting or forecasting probabilities.""")

md("""### Probability and tournament-size checks

Every simulated tournament must contain exactly 32 Round-of-32 teams, 16 Round-of-16 teams, eight quarter-finalists, four semi-finalists, two finalists, and one champion. We verify those counts in every replicate, confirm stage probabilities decline monotonically for each team, and check that title odds sum to one.""")
code("""per_simulation_counts = reach_flags.sum(axis=1)
if not np.all(per_simulation_counts == expected_team_counts):
    raise ValueError("At least one simulation has an invalid number of teams reaching a stage.")
if not np.all(np.diff(reach_probabilities, axis=1) <= 1e-12):
    raise ValueError("A team's later-stage probability cannot exceed its earlier-stage probability.")
if not np.isclose(reach_probabilities[:, -1].sum(), 1.0, atol=1e-12):
    raise ValueError("Title probabilities must sum to one.")

probability_checks = pd.DataFrame({
    "stage": stage_names,
    "mean_teams_reaching_per_simulation": per_simulation_counts.mean(axis=0),
    "required_teams_per_simulation": expected_team_counts,
    "probability_sum_across_teams": reach_probabilities.sum(axis=0),
})
display(probability_checks.round(4))
""")
md("""### Takeaway

All six reach counts match the tournament format, and the title probabilities sum to one. Earlier-round probability sums equal the number of teams that must reach those rounds, which is an exact conservation check rather than a model-fit claim.""")

md("""### Monte Carlo convergence check

The 1,000-run estimate uses the first 1,000 replicates of the same seeded 10,000-run simulation. We compare title odds team-by-team and summarize the largest and root-mean-square changes in percentage points; finite-simulation noise remains even when these values are small.""")
code("""title_odds_1000 = reach_flags[:1_000, :, -1].mean(axis=0)
title_odds_10000 = reach_flags[:, :, -1].mean(axis=0)
title_convergence = pd.DataFrame({
    "team_id": team_ids,
    "team_name": teams.team_name,
    "title_odds_1000": title_odds_1000,
    "title_odds_10000": title_odds_10000,
})
title_convergence["absolute_change_pp"] = (
    title_convergence.title_odds_10000 - title_convergence.title_odds_1000
).abs() * 100
convergence_summary = pd.DataFrame([{
    "runs_compared": "1,000 vs 10,000",
    "maximum_absolute_change_pp": title_convergence.absolute_change_pp.max(),
    "root_mean_square_change_pp": np.sqrt(np.mean(title_convergence.absolute_change_pp ** 2)),
}])
display(convergence_summary.round(3))
display(title_convergence.nlargest(10, "absolute_change_pp")[
    ["team_name", "title_odds_1000", "title_odds_10000", "absolute_change_pp"]
].round(4))
""")
md("""### Takeaway

The convergence table quantifies Monte Carlo variation at 1,000 versus 10,000 runs, with the largest team-level changes shown. It does not measure uncertainty in the Elo formula, the assumed draw rate, bracket, or underlying dataset.""")

md("""### Title-odds chart

We plot the title probability for all 48 teams so long shots remain visible alongside favorites. The percentages are Monte Carlo frequencies under the stated assumptions, not certainties.""")
code("""title_plot = team_reach.sort_values("Title", ascending=True)
fig, ax = plt.subplots(figsize=(10, 14))
ax.barh(title_plot.team_name, title_plot.Title * 100, color="#277da1")
label_axes(ax, "Elo-only title odds from 10,000 tournament simulations",
           "Estimated title probability (%)", "Team")
ax.tick_params(axis="y", labelsize=8)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "07_title_odds.png", dpi=170, bbox_inches="tight")
plt.show()
plt.close(fig)
""")
md("""### Takeaway

The chart compares the full range of pre-tournament Elo-based title odds. A large rating advantage can raise a team's odds, but one title per simulated tournament and many interacting matchups leave substantial uncertainty.""")

md("""### Stage-reach heatmap

We display every team's probability of reaching each stage, sorted by title odds. This makes the progression from group qualification through the championship visible while preserving the distinction between reaching a round and winning the title.""")
code("""heatmap_data = team_reach.set_index("team_name")[stage_names].to_numpy()
fig, ax = plt.subplots(figsize=(10, 15))
image = ax.imshow(heatmap_data, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
ax.set_xticks(range(len(stage_names)), stage_names, rotation=25, ha="right")
ax.set_yticks(range(len(team_reach)), team_reach.team_name, fontsize=7)
label_axes(ax, "Stage-reach probabilities by team", "Tournament stage reached", "Team (ordered by title odds)")
fig.colorbar(image, ax=ax, label="Estimated probability")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "07_stage_reach_heatmap.png", dpi=170, bbox_inches="tight")
plt.show()
plt.close(fig)
""")
md("""### Takeaway

The heatmap shows cumulative reach probabilities: each column should be no greater than the previous one for any team. Differences across teams reflect only the Elo-only simulation assumptions and the fixed bracket.""")

md("""### Comparison with the recorded tournament

Only after all simulation probabilities are fixed do we load `matches.csv` and `tournament_stages.csv`. We identify the actual champion, runner-up, and four semi-finalists by team IDs, then compare Spain, Argentina, England, and France with their pre-tournament title-odds ranks. This comparison evaluates one recorded tournament; it does not refit or alter probabilities.""")
code("""actual_matches = load_csv("matches.csv")
stage_lookup = load_csv("tournament_stages.csv").set_index("stage_id")["stage_name"]
actual_matches["stage_name"] = actual_matches.stage_id.map(stage_lookup)
final_rows = actual_matches.loc[actual_matches.stage_name.eq("Final")]
semifinal_rows = actual_matches.loc[actual_matches.stage_name.eq("Semi-finals")]
if len(final_rows) != 1 or len(semifinal_rows) != 2:
    raise ValueError("Expected one recorded final and two recorded semi-final matches.")
actual_final = final_rows.iloc[0]
if actual_final.home_score > actual_final.away_score:
    actual_champion_id, actual_runner_up_id = actual_final.home_team_id, actual_final.away_team_id
elif actual_final.away_score > actual_final.home_score:
    actual_champion_id, actual_runner_up_id = actual_final.away_team_id, actual_final.home_team_id
elif pd.notna(actual_final.home_penalty_score) and pd.notna(actual_final.away_penalty_score):
    actual_champion_id = (
        actual_final.home_team_id if actual_final.home_penalty_score > actual_final.away_penalty_score
        else actual_final.away_team_id
    )
    actual_runner_up_id = (
        actual_final.away_team_id if actual_champion_id == actual_final.home_team_id
        else actual_final.home_team_id
    )
else:
    raise ValueError("The recorded final is tied without a shootout winner.")
actual_semifinalist_ids = set(semifinal_rows.home_team_id) | set(semifinal_rows.away_team_id)
if len(actual_semifinalist_ids) != 4:
    raise ValueError("The two semi-final matches must contain four distinct teams.")

team_names = teams.set_index("team_id")["team_name"]
odds_by_id = team_reach.set_index("team_id")
top_eight_ids = set(team_reach.nlargest(8, "Title").team_id)
requested_names = ["Spain", "Argentina", "England", "France"]
actual_comparison = team_reach.loc[team_reach.team_name.isin(requested_names),
    ["team_id", "team_name", "elo_rating", "title_rank", "Title"]].copy()
actual_status = {}
for team_id in actual_semifinalist_ids:
    actual_status[team_id] = "Semi-finalist"
actual_status[actual_champion_id] = "Champion"
actual_status[actual_runner_up_id] = "Runner-up"
actual_comparison["recorded_finish"] = actual_comparison.team_id.map(actual_status).fillna("Other")
actual_comparison["top_8_in_title_odds"] = actual_comparison.team_id.isin(top_eight_ids)
display(actual_comparison.sort_values("title_rank").round(4))
top_eight_semifinalists = len(actual_semifinalist_ids & top_eight_ids)
print("Recorded semi-finalists:", ", ".join(sorted(team_names.loc[list(actual_semifinalist_ids)].tolist())))
print(f"Actual semi-finalists in the simulation's top eight: {top_eight_semifinalists}/4.")
""")
md("""### Takeaway

This table compares Elo-only pre-tournament ranks with the dataset's recorded outcomes, using IDs to establish teams and results. It is a retrospective check, not evidence that odds were well calibrated from a single tournament.""")

md("""We characterize whether the recorded champion was an odds favorite or a surprise, while keeping calibration claims appropriately limited. The actual semifinalist hit count is also reported against the simulation's top eight.""")
code("""champion_row = actual_comparison.loc[actual_comparison.team_id.eq(actual_champion_id)]
champion_name = team_names.loc[actual_champion_id]
champion_rank = int(odds_by_id.loc[actual_champion_id, "title_rank"])
champion_odds = float(odds_by_id.loc[actual_champion_id, "Title"])
if champion_rank <= 4:
    surprise_label = "The simulation was not surprised by the recorded champion, which ranked among its top four favorites."
elif champion_rank <= 8:
    surprise_label = "The recorded champion was in the simulation's top eight, but outside its top four."
else:
    surprise_label = "The simulation was surprised by the recorded champion, which ranked outside its top eight."
print(f"{surprise_label} {champion_name} ranked {champion_rank} with title odds of {champion_odds:.1%}.")
print(
    f"{top_eight_semifinalists} of the four recorded semi-finalists ranked in the simulation's top eight."
)
print(
    "One tournament cannot establish calibration: the simulation is an illustrative Elo baseline, "
    "and its draw, scoreline, tie-break, and bracket assumptions were not fitted to historical data."
)
""")
md("""### Takeaway

Use the champion rank and semifinalist count to describe whether this particular outcome surprised the model. A single tournament supplies too few outcomes to say that the simulation is calibrated or miscalibrated.""")

md("""## Part 2 - Final insights from notebooks 01-07

I consolidate the main results below, combining notebook 01's audit, notebooks 02-06's descriptive and predictive analyses, and this simulation. The findings are observations about this supplied dataset, which may be synthetic or forecast data; they are not verified real-world World Cup facts.""")
code("""# Recheck data-quality counts that can be derived directly from the source tables.
player_stats = load_csv("player_stats.csv")
team_match_stats = load_csv("match_team_stats.csv")
possession_totals = team_match_stats.groupby("match_id").possession_pct.sum()
possession_out_of_range = int(((possession_totals < 99) | (possession_totals > 101)).sum())
empty_shot_columns = [
    field for field in ["shots", "shots_on_target"]
    if field in player_stats and player_stats[field].isna().all()
]
top_simulated = team_reach.iloc[0]
recorded_semifinalist_names = sorted(team_names.loc[list(actual_semifinalist_ids)].tolist())
key_findings = pd.DataFrame([
    {"#": 1, "Finding": "The supplied tournament contains 48 teams in 12 four-team groups and 104 matches; group assignment and Elo are present for all teams."},
    {"#": 2, "Finding": "Notebook 01 found event-to-player totals agree for goals, own goals, assists, and cards, supporting several core count fields."},
    {"#": 3, "Finding": f"Possession totals fall outside 99-101% in {possession_out_of_range} matches; totals as low as {possession_totals.min():.0f}% indicate a material measurement or export issue."},
    {"#": 4, "Finding": f"Player shot fields are unavailable: {', '.join(empty_shot_columns)} are entirely empty, limiting player attacking analysis and clustering."},
    {"#": 5, "Finding": "Notebook 01 flags seven short or potentially truncated player names and 61 market values beyond its 3xIQR screen; values and identities need source verification."},
    {"#": 6, "Finding": "xG correlates strongly with team-match goals (r about 0.81), but average xG is about 0.29 below goals per match; xG is informative, not perfectly calibrated."},
    {"#": 7, "Finding": "Notebook 05's classifiers did not beat the Elo/market-value baselines; the 32-match knockout holdout is too small for confident fine-grained comparisons."},
    {"#": 8, "Finding": "In grouped validation, raw xG predicted goals better than either Poisson recalibration; the Poisson models added no reliable predictive value."},
    {"#": 9, "Finding": "Player-rate clustering selected k=2, but separated 250 eligible players from a seven-player, higher-card-rate group; the imbalance makes the tiny cluster especially fragile."},
    {"#": 10, "Finding": f"The Elo-only simulation's highest title odds went to {top_simulated.team_name} ({top_simulated.Title:.1%}); {top_eight_semifinalists}/4 recorded semi-finalists appeared in its top eight."},
])
display(key_findings)
""")
md("""### Takeaway

The findings combine data integrity, model comparisons, and the simulation rather than treating any single model as definitive. In particular, missing player fields, inconsistent possession, and limited match counts constrain conclusions across the project.""")

md("""### Surprising or counter-intuitive findings

- The direct raw-xG predictor beat its fitted Poisson recalibrations in grouped validation, even though a Poisson model's in-sample fit looked reasonable.
- Player clustering's strongest split was a tiny, card-heavy cluster rather than distinct attacking roles; fully missing shot counts prevent shot-based player styles.
- A possession sum that appears valid for most matches still fails the 99-101% check in a substantial minority, so apparently precise team comparisons need caution.
- Notebook 05's Elo and market-value baselines were stronger than the tested classifiers in this tournament sample, a reminder that added model complexity did not add value here.""")

md("""### Data-quality problems and how they limit conclusions

- **Empty shot columns:** `player_stats.csv` has no player shots or shots-on-target values, and the audit also found empty player-stat columns in the universal extract. I exclude these fields instead of treating missing as zero.
- **Possession:** 24 match totals fall outside 99-101%; I keep these recorded observations flagged and avoid relying on possession alone as a precise match measure.
- **Market values:** notebook 01's outlier screen flags 61 values beyond 3xIQR. Values are estimates with unverified units/source, so I treat them as rough context rather than ground truth.
- **Player names:** seven names look short or truncated and two exact name strings recur across distinct player IDs. I use IDs for joins and do not silently repair names.
- **Sample size and provenance:** the analysis covers only 104 matches from one unverified dataset. Results may be synthetic or forecast data and cannot establish general tournament laws.
- **Simulation inputs:** the Elo values and group assignments are assumed valid pre-tournament inputs; the 24% draw share, simulated group scorelines, random tie-break lottery, and Elo-seeded bracket are assumptions, not fitted facts.""")

md("""### What the data cannot tell me

- I cannot verify that these scores, squads, player statistics, market values, or Elo ratings represent official, real-world 2026 records.
- I cannot infer injuries, tactical instructions, player fitness, coaching decisions, motivation, or why a team performed as it did.
- These observational data cannot establish causal host, altitude, possession, referee, or rest effects.
- Sparse player features and missing shots prevent a full assessment of chance creation, defensive actions, or individual quality.
- One tournament cannot establish probability calibration, future tournament performance, or stable title odds.""")

md("""### Recommended further analysis

1. Reconcile the 24 possession discrepancies and confirm the source, units, and provenance of the market values and Elo ratings.
2. Obtain a verified player event feed with shots, shots on target, minutes, and stable player IDs before attempting richer player-role or chance-quality models.
3. Validate score, event, lineup, and group tie-break rules against official match records; resolve short/truncated names using IDs and a trusted roster source.
4. Calibrate Elo outcome and draw probabilities on multiple historical tournaments using time-based validation, then validate the third-place bracket mapping against the official tournament rules.
5. Reassess classifier and goal-model value on a larger multi-tournament dataset, with uncertainty clustered by match and team.
6. Repeat the simulation with model uncertainty, injuries/squad availability, home/host effects supported by evidence, and several plausible bracket/tie-break scenarios.""")

md("""## Summary and what's next

I simulated 10,000 complete tournaments using only the supplied group assignments and pre-tournament Elo, checked stage totals and convergence, and compared actual outcomes only after the odds were fixed. The resulting probabilities are a transparent baseline, not a calibrated forecast: the draw rate, group scoreline tie-breaks, and missing official third-place bracket placement remain important assumptions. Across notebooks 01-06, data-integrity problems and small samples limit prediction more than model complexity can repair. I recommend resolving the source-data issues and validating against multiple verified tournaments before using these odds operationally.""")

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = ROOT / "notebooks" / "07_tournament_simulation_and_insights.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Wrote {out} with {len(cells)} cells.")
