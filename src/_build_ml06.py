import json
from pathlib import Path

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(True)})


md("""# 06 — Goals, styles, clusters, and anomalies

**Purpose.** Model match goals, group players and teams by their statistical profiles, and identify unusually extreme observations with transparent reasons.

**Inputs.** `matches.csv`, `match_team_stats.csv`, `player_stats.csv`, `squads_and_players.csv`, `teams.csv`, and `tournament_stages.csv`.

**Questions answered.** Do expected goals explain scored goals out of sample? Which player and team styles form distinct clusters? How do the champion and finalist fit those team styles? Which matches and players are statistical anomalies, and what feature most explains each flag?

**Assumptions and cautions.** Match goals use the recorded scoreline; penalty shootout kicks are not goals in the match score. For the Poisson model, both team rows from a match stay in the same cross-validation fold. Player rates use a 300-minute minimum to limit tiny-denominator noise. Missing player rates are imputed within the documented clustering workflow, not silently converted to zero. Team averages use all 104 fixtures and therefore have unequal sample sizes. The supplied tournament's provenance is not independently verified.""")

md("""## 1. Load and validate analysis tables

We load match, team-match, player, roster, stage, and team tables. Joins use only stable IDs, and row-count checks catch accidental many-to-many duplication before modeling.""")
code("""from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance, silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from src.data_utils import FIGURES_DIR, MODELS_DIR, id_join, label_axes, load_csv, prepare_output_dirs

SEED = 2026
prepare_output_dirs()
matches = load_csv("matches.csv")
team_match = load_csv("match_team_stats.csv")
players = load_csv("player_stats.csv")
roster = load_csv("squads_and_players.csv")
teams = load_csv("teams.csv")
stages = load_csv("tournament_stages.csv")
assert matches.match_id.is_unique, "matches.csv must have one row per match."
assert not team_match.duplicated(["match_id", "team_id"]).any(), "Each match/team pair must be unique."
assert players.player_id.is_unique and roster.player_id.is_unique, "Player IDs must be unique."
display(pd.DataFrame([
    {"table": "matches", "rows": len(matches)},
    {"table": "match_team_stats", "rows": len(team_match)},
    {"table": "player_stats", "rows": len(players)},
    {"table": "squads_and_players", "rows": len(roster)},
]))
""")
md("""### Takeaway

There are 104 fixtures and 208 match/team observations. Stable match, team, and player IDs are the only join keys used in this notebook.""")

md("""## 2. Goal prediction: Poisson regression and xG

Each match becomes two team-level observations, with the corresponding recorded goals and expected goals. We compare a training-fold mean baseline, a Poisson model using xG alone, and a Poisson model using xG plus home/away status. Grouped folds prevent the two sides of one fixture from leaking across train and validation.""")
code("""home_rows = matches[["match_id", "home_team_id", "home_score", "home_xg"]].rename(
    columns={"home_team_id": "team_id", "home_score": "goals", "home_xg": "xg"})
home_rows["is_home"] = 1
away_rows = matches[["match_id", "away_team_id", "away_score", "away_xg"]].rename(
    columns={"away_team_id": "team_id", "away_score": "goals", "away_xg": "xg"})
away_rows["is_home"] = 0
goal_data = pd.concat([home_rows, away_rows], ignore_index=True)
goal_data["goals"] = pd.to_numeric(goal_data.goals, errors="coerce")
goal_data["xg"] = pd.to_numeric(goal_data.xg, errors="coerce")
goal_data = goal_data.dropna(subset=["goals", "xg"]).reset_index(drop=True)
goal_data["xg"] = goal_data.xg.clip(lower=0)
goal_models = {
    "Mean-goals baseline": None,
    "Poisson: xG only": ["xg"],
    "Poisson: xG + home status": ["xg", "is_home"],
}
goal_folds = GroupKFold(n_splits=5)
goal_predictions = {name: np.full(len(goal_data), np.nan) for name in goal_models}
for train_idx, valid_idx in goal_folds.split(goal_data, goal_data.goals, groups=goal_data.match_id):
    train, valid = goal_data.iloc[train_idx], goal_data.iloc[valid_idx]
    goal_predictions["Mean-goals baseline"][valid_idx] = train.goals.mean()
    for model_name, features in list(goal_models.items())[1:]:
        model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.1, max_iter=1000))
        model.fit(train[features], train.goals)
        goal_predictions[model_name][valid_idx] = model.predict(valid[features]).clip(min=1e-8)
goal_scores = []
for name, predicted in goal_predictions.items():
    goal_scores.append({
        "model": name,
        "mae": mean_absolute_error(goal_data.goals, predicted),
        "mean_poisson_deviance": mean_poisson_deviance(goal_data.goals, predicted),
        "mean_prediction": predicted.mean(),
    })
goal_scores = pd.DataFrame(goal_scores).sort_values("mean_poisson_deviance")
display(goal_scores.round(4))
""")
md("""### Takeaway

Lower mean absolute error and Poisson deviance indicate better predictions; folds keep both teams from each fixture together. The xG models are predictive associations, not causal estimates, and only 104 independent fixtures support this comparison.""")

md("""We compare recorded goals with xG directly and calculate overall error, correlation, and the calibration slope. The slope is descriptive: a value below one means observed goals vary less per unit xG in this sample.""")
code("""goal_correlation = goal_data[["goals", "xg"]].corr().iloc[0, 1]
calibration_slope, calibration_intercept = np.polyfit(goal_data.xg, goal_data.goals, 1)
goal_calibration = pd.DataFrame([{
    "team_match_observations": len(goal_data),
    "mean_goals": goal_data.goals.mean(),
    "mean_xg": goal_data.xg.mean(),
    "goals_minus_xg": (goal_data.goals - goal_data.xg).mean(),
    "correlation_goals_xg": goal_correlation,
    "calibration_slope": calibration_slope,
    "calibration_intercept": calibration_intercept,
}])
display(goal_calibration.round(4))
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(goal_data.xg, goal_data.goals, alpha=0.55, color="#277da1", edgecolor="white", linewidth=0.3)
line_x = np.linspace(0, goal_data.xg.max(), 100)
ax.plot(line_x, calibration_intercept + calibration_slope * line_x, color="#f94144", label="Fitted linear trend")
ax.plot(line_x, line_x, color="black", linestyle="--", label="Goals = xG reference")
label_axes(ax, "Recorded goals versus expected goals", "Expected goals (xG)", "Recorded match goals")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "06_goals_vs_xg.png", dpi=160, bbox_inches="tight")
plt.show()
plt.close(fig)
""")
md("""### Takeaway

xG gives an estimate of chance quality, not an exact goal count for a single match. The scatter and fitted trend show whether expected goals track average scoring and where high-scoring or low-scoring fixtures depart from expectation.""")

md("""We refit the xG-only Poisson model on all available team-match observations and save it for reproducible inspection. Cross-validated scores above, not the in-sample refit, are the evidence for predictive performance.""")
code("""xg_goal_model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.1, max_iter=1000))
xg_goal_model.fit(goal_data[["xg"]], goal_data.goals)
joblib.dump(xg_goal_model, MODELS_DIR / "06_poisson_goals_from_xg.joblib")
print("Saved the full-data xG-only Poisson model to outputs/models/.")
""")
md("""### Takeaway

The saved estimator is a fitted reference model, not a tournament-ready forecaster. Its performance should be judged by the grouped out-of-fold metrics above and revisited with a larger, multi-tournament dataset.""")

md("""## 3. Player-rate clusters

We calculate per-90 rates for goals, assists, shots, shots on target, and cards. Players with at least 300 recorded minutes enter clustering; numerical missingness is imputed at each position's median, while position is represented explicitly as categorical information. We compare silhouette scores for several cluster counts rather than assuming a preferred number.""")
code("""rate_fields = ["goals", "assists", "shots", "shots_on_target", "yellow_cards", "red_cards"]
for col in rate_fields + ["minutes_played"]:
    players[col] = pd.to_numeric(players[col], errors="coerce")
players["position"] = players.position.fillna("Unknown").astype(str).str.upper().str.strip()
player_cluster = players.loc[players.minutes_played.ge(300)].copy()
player_cluster["position"] = player_cluster.position.replace({"MF": "MID", "FW": "FWD"})
per90_columns = []
for col in rate_fields:
    rate_col = f"{col}_per90"
    player_cluster[rate_col] = player_cluster[col] / player_cluster.minutes_played * 90
    per90_columns.append(rate_col)
missing_rate_summary = pd.DataFrame({
    "stat": rate_fields,
    "missing_rate_count": [player_cluster[c].isna().sum() for c in rate_fields],
    "eligible_players": len(player_cluster),
})
display(missing_rate_summary)
""")
md("""### Takeaway

The missing-rate table distinguishes absent statistics from a true recorded zero. Position-specific median imputation is a modeling convenience; the original coverage gaps remain visible and clusters should be treated as exploratory summaries.""")

md("""We transform numeric rates and one-hot encoded position, then compare K-means solutions from two through six clusters using silhouette score. A higher score means tighter, better-separated groups under this chosen feature representation; it does not prove that player roles are naturally discrete.""")
code("""numeric_transform = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
position_transform = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
player_preprocessor = ColumnTransformer([
    ("rates", numeric_transform, per90_columns),
    ("position", position_transform, ["position"]),
])
player_matrix = player_preprocessor.fit_transform(player_cluster)
player_k_scores = []
for k in range(2, 7):
    candidate = KMeans(n_clusters=k, n_init=20, random_state=SEED)
    labels = candidate.fit_predict(player_matrix)
    player_k_scores.append({"k": k, "silhouette": silhouette_score(player_matrix, labels)})
player_k_scores = pd.DataFrame(player_k_scores)
best_player_k = int(player_k_scores.loc[player_k_scores.silhouette.idxmax(), "k"])
player_kmeans = KMeans(n_clusters=best_player_k, n_init=20, random_state=SEED)
player_cluster["cluster"] = player_kmeans.fit_predict(player_matrix)
display(player_k_scores.round(4))
""")
md("""### Takeaway

We select the cluster count with the highest silhouette score among the tested values, not by inspecting which choice makes the most attractive story. Neighboring k values may be nearly tied, so the chosen solution is one defensible summary rather than a definitive taxonomy.""")

md("""We summarize each group with its most common position, player count, median minutes, and median per-90 output. These summaries help translate numeric clusters into plain-language styles without using player names to construct any join.""")
code("""player_cluster_profile = player_cluster.groupby("cluster").agg(
    players=("player_id", "size"),
    common_position=("position", lambda s: s.mode().iloc[0]),
    median_minutes=("minutes_played", "median"),
    **{f"median_{c}": (c, "median") for c in per90_columns},
).reset_index()
display(player_cluster_profile.round(3))
""")
md("""### Takeaway

Read clusters comparatively: groups with higher shot and goal rates are more attack-involved, while lower scoring rates and a defensive-position majority suggest a more defensive profile. Per-90 rates do not measure tactical quality and can still reflect team and opponent differences.""")

md("""A position-colored scatter plot shows the learned clusters in the two most attack-oriented rates. The plot is a projection of a higher-dimensional solution, so apparent overlap here does not mean the fitted clusters are identical.""")
code("""fig, ax = plt.subplots(figsize=(8, 6))
for position, subset in player_cluster.groupby("position"):
    ax.scatter(subset["shots_per90"], subset["goals_per90"], c=subset["cluster"],
               cmap="tab10", alpha=0.62, label=position, s=24)
label_axes(ax, f"Player clusters by per-90 attacking rates (k={best_player_k})",
           "Shots per 90 minutes", "Goals per 90 minutes")
ax.legend(title="Position", fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "06_player_rate_clusters.png", dpi=160, bbox_inches="tight")
plt.show()
plt.close(fig)
""")
md("""### Takeaway

Players with similar projected rates can still differ on assists, discipline, minutes, and position. Use the profile table alongside this chart; neither cluster membership nor a high rate is a ranking of player quality.""")

md("""## 4. Team style clusters

We calculate each team's average possession, shots, xG, fouls, and corners across its match appearances. Expected goals are attached to match/team rows using match and team IDs. Silhouette scores guide the selected k, and we identify the champion/finalists from the recorded final score rather than a name-based lookup.""")
code("""home_xg = matches[["match_id", "home_team_id", "home_xg"]].rename(
    columns={"home_team_id": "team_id", "home_xg": "xg"})
away_xg = matches[["match_id", "away_team_id", "away_xg"]].rename(
    columns={"away_team_id": "team_id", "away_xg": "xg"})
xg_by_team_match = pd.concat([home_xg, away_xg], ignore_index=True)
team_match_profile = team_match.merge(
    xg_by_team_match, on=["match_id", "team_id"], validate="one_to_one")
team_features = ["possession_pct", "total_shots", "xg", "fouls", "corners"]
for col in team_features:
    team_match_profile[col] = pd.to_numeric(team_match_profile[col], errors="coerce")
team_profiles = team_match_profile.groupby("team_id")[team_features].mean().reset_index()
team_profiles = id_join(team_profiles, teams[["team_id", "team_name"]], on="team_id",
                        validate="one_to_one")
final_stage_id = stages.loc[stages.stage_name.str.lower().eq("final"), "stage_id"].iloc[0]
final = matches.loc[matches.stage_id.eq(final_stage_id)]
if len(final) != 1:
    raise ValueError(f"Expected exactly one final match; found {len(final)}.")
final = final.iloc[0]
if final.home_score == final.away_score:
    if pd.isna(final.home_penalty_score) or pd.isna(final.away_penalty_score):
        raise ValueError("The final is tied but its shootout winner is unavailable.")
    champion_id = final.home_team_id if final.home_penalty_score > final.away_penalty_score else final.away_team_id
else:
    champion_id = final.home_team_id if final.home_score > final.away_score else final.away_team_id
finalist_ids = [final.home_team_id, final.away_team_id]
team_profiles["finalist_status"] = np.where(
    team_profiles.team_id.eq(champion_id), "Champion",
    np.where(team_profiles.team_id.isin(finalist_ids), "Finalist", "Other"))
team_matrix = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit_transform(
    team_profiles[team_features])
team_k_scores = []
for k in range(2, 7):
    candidate = KMeans(n_clusters=k, n_init=20, random_state=SEED)
    labels = candidate.fit_predict(team_matrix)
    team_k_scores.append({"k": k, "silhouette": silhouette_score(team_matrix, labels)})
team_k_scores = pd.DataFrame(team_k_scores)
best_team_k = int(team_k_scores.loc[team_k_scores.silhouette.idxmax(), "k"])
team_kmeans = KMeans(n_clusters=best_team_k, n_init=20, random_state=SEED)
team_profiles["cluster"] = team_kmeans.fit_predict(team_matrix)
team_styles = team_profiles.sort_values(["finalist_status", "team_name"], ascending=[True, True])
display(team_k_scores.round(4))
display(team_styles[["team_name", "finalist_status", "cluster", *team_features]].round(2))
""")
md("""### Takeaway

The profile table places the champion and runner-up alongside all other teams under the same match-average features. These clusters describe observed styles in this tournament only; the teams have unequal numbers of matches, and the semifinalists' later fixtures contribute to their profiles.""")

md("""We visualize team clusters using possession and xG, with marker shape distinguishing the champion and finalist. The selected style features include more than these two axes, so the figure is a readable projection rather than the full clustering space.""")
code("""fig, ax = plt.subplots(figsize=(9, 6))
markers = {"Other": "o", "Finalist": "s", "Champion": "*"}
for status, subset in team_profiles.groupby("finalist_status"):
    ax.scatter(subset["possession_pct"], subset["xg"], c=subset["cluster"], cmap="tab10",
               marker=markers[status], s=150 if status == "Champion" else 85,
               edgecolor="black", linewidth=0.5, label=status, alpha=0.82)
for row in team_profiles.loc[team_profiles.finalist_status.ne("Other")].itertuples():
    ax.annotate(row.team_name, (row.possession_pct, row.xg), xytext=(5, 5),
                textcoords="offset points", fontsize=9)
label_axes(ax, f"Team style clusters (k={best_team_k})",
           "Average possession (%)", "Average expected goals per match")
ax.legend(title="Final-stage status")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "06_team_style_clusters.png", dpi=160, bbox_inches="tight")
plt.show()
plt.close(fig)
""")
md("""### Takeaway

Marker shape makes the finalists easy to locate, while color shows their assigned style cluster. A team's position on this chart is descriptive and should not be interpreted as a causal explanation for its tournament finish.""")

md("""## 5. Match and player anomaly screening

We use robust median/MAD z-scores rather than an opaque anomaly label. Matches are screened on total goals, xG, shots, possession imbalance, and cards; eligible players are screened on per-90 rates within position. A row is flagged when at least one feature exceeds 3.5 robust standard deviations, and the largest-deviation feature is shown as the reason.""")
code("""team_match_numeric = team_match.copy()
numeric_match_cols = ["goals_for", "total_shots", "possession_pct", "yellow_cards", "red_cards", "fouls"]
for col in numeric_match_cols:
    team_match_numeric[col] = pd.to_numeric(team_match_numeric[col], errors="coerce")
match_summary = team_match_numeric.groupby("match_id").agg(
    total_goals=("goals_for", "sum"),
    total_shots=("total_shots", "sum"),
    possession_imbalance=("possession_pct", lambda s: abs(s.iloc[0] - s.iloc[1])),
    total_cards=("yellow_cards", "sum"),
    total_red_cards=("red_cards", "sum"),
    total_fouls=("fouls", "sum"),
).reset_index()
xg_match = matches[["match_id", "home_xg", "away_xg"]].copy()
xg_match["total_xg"] = xg_match.home_xg + xg_match.away_xg
xg_match["xg_imbalance"] = (xg_match.home_xg - xg_match.away_xg).abs()
match_summary = id_join(match_summary, xg_match[["match_id", "total_xg", "xg_imbalance"]],
                        on="match_id", validate="one_to_one")
match_anomaly_features = ["total_goals", "total_shots", "possession_imbalance",
                          "total_cards", "total_red_cards", "total_fouls", "total_xg", "xg_imbalance"]

def robust_scores(frame):
    median = frame.median()
    mad = (frame - median).abs().median()
    scale = 1.4826 * mad
    fallback = frame.std(ddof=0).replace(0, 1)
    scale = scale.where(scale.gt(0), fallback).replace(0, 1)
    return (frame - median) / scale

match_robust_z = robust_scores(match_summary[match_anomaly_features]).abs()
match_summary["max_abs_robust_z"] = match_robust_z.max(axis=1)
match_summary["reason"] = match_robust_z.idxmax(axis=1)
match_anomalies = match_summary.loc[match_summary.max_abs_robust_z.ge(3.5)].sort_values(
    "max_abs_robust_z", ascending=False)
match_anomalies = id_join(match_anomalies, matches[["match_id", "home_team_id", "away_team_id",
    "home_score", "away_score", "stage_id"]], on="match_id", validate="one_to_one")
match_anomalies = id_join(match_anomalies, stages, on="stage_id", validate="many_to_one")
display(match_anomalies[["match_id", "stage_name", "home_score", "away_score", "total_xg",
                         "total_shots", "reason", "max_abs_robust_z"]].round(2))
""")
md("""### Takeaway

Each flagged match has a transparent trigger in the `reason` column, such as an unusually high goal total or possession imbalance. Robust z-scores identify statistical extremity, not data errors or misconduct; unflagged fixtures can still be important.""")

md("""We apply the same screening idea to eligible player rates, calculating robust deviations within position so goalkeepers are not compared directly with forwards. We join roster context by `player_id` only and display the highest-scoring flags with the feature that triggered them.""")
code("""player_rate_frame = player_cluster[per90_columns].copy()
player_robust_z = pd.DataFrame(index=player_cluster.index, columns=per90_columns, dtype=float)
for position, indexes in player_cluster.groupby("position").groups.items():
    player_robust_z.loc[indexes] = robust_scores(player_rate_frame.loc[indexes])
player_robust_z = player_robust_z.abs()
player_cluster["max_abs_robust_z"] = player_robust_z.max(axis=1)
player_cluster["reason"] = player_robust_z.idxmax(axis=1)
player_anomalies = player_cluster.loc[player_cluster.max_abs_robust_z.ge(3.5)].copy()
player_anomalies = id_join(player_anomalies, roster[["player_id", "player_name", "team_id"]],
                           on="player_id", validate="one_to_one", suffixes=("", "_roster"))
player_anomalies = id_join(player_anomalies, teams[["team_id", "team_name"]],
                           on="team_id", validate="many_to_one")
display(player_anomalies.sort_values("max_abs_robust_z", ascending=False)[
    ["player_name", "team_name", "position", "minutes_played", "reason", "max_abs_robust_z",
     *per90_columns]].head(20).round(3))
""")
md("""### Takeaway

The player flags are unusual rates relative to other players at the same position, not claims of exceptional ability or suspicious conduct. The minimum-minutes rule and within-position comparison reduce—but do not eliminate—small-sample and role-comparability problems.""")

md("""## Summary and what's next

We compared grouped-fold Poisson goal models with a mean baseline, assessed goals against xG, clustered player rates and team styles using silhouette-selected k, located the champion and finalist from the recorded final, and flagged matches/players with robust z-scores plus explicit reasons. The strongest conclusions are descriptive: xG tracks average scoring but not individual outcomes, and clusters depend on feature choices and missingness. A single tournament is too small to treat these models or clusters as stable football laws. Notebook 07 simulates tournament title odds and consolidates the project's findings, limitations, and recommendations.""")

notebook = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = Path(__file__).resolve().parents[1] / "notebooks" / "06_ml_goals_clustering_anomalies.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Wrote {out} with {len(cells)} cells.")
