import json
from pathlib import Path

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(True)})


md("""# 06 — Goals, styles, clusters, and anomalies

**Purpose.** Model match goals, group players and teams by their statistical profiles, and identify unusually extreme observations with transparent reasons.

**Inputs.** Files are read from `data/`: `matches.csv`, `match_team_stats.csv`, `player_stats.csv`, `squads_and_players.csv`, `teams.csv`, `tournament_stages.csv`, `match_prediction_features_X.csv`, and `match_prediction_targets_y.csv`. The fitted classifier from notebook 05 is read from `outputs/models/`.

**Questions answered.** Do expected goals explain scored goals out of sample? Which player and team styles form distinct clusters? How do the champion and finalist fit those team styles? Which matches and players are statistical anomalies, and what feature most explains each flag?

**Assumptions and cautions.** Match goals use the recorded scoreline; penalty shootout kicks are not goals in the match score. Goal predictions are evaluated by grouped cross-validation, with both sides of each match kept together. Player rates use a 300-minute minimum; fields that are entirely missing are excluded and documented rather than imputed. Team averages use all 104 fixtures, so finalists have more appearances than group-stage teams. Anomaly flags are descriptive, not evidence of errors or misconduct. The supplied tournament's provenance is not independently verified.""")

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
from sklearn.inspection import permutation_importance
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
np.random.seed(SEED)
rng = np.random.default_rng(SEED)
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

Each match becomes two team-level observations, with the corresponding recorded goals and expected goals. We compare raw xG used directly as the goal prediction, a training-fold mean baseline, and Poisson regressions using xG with and without home status. Grouped folds prevent the two sides of one fixture from leaking across train and validation. The raw-xG comparison tests whether recalibrating the same information improves prediction; it does not test whether xG adds information beyond itself.""")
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
if len(goal_data.match_id.unique()) != len(matches) or not goal_data.groupby("match_id").size().eq(2).all():
    raise ValueError("Both team-level goal rows must be available for every match.")
if (goal_data.goals < 0).any():
    raise ValueError("Poisson regression requires non-negative goal counts.")
goal_model_features = {
    "Poisson: xG": ["xg"],
    "Poisson: xG + home status": ["xg", "is_home"],
}
goal_model_names = ["Training-fold mean", "Raw xG predictor", *goal_model_features]
goal_folds = GroupKFold(n_splits=5)
goal_predictions = {name: np.full(len(goal_data), np.nan) for name in goal_model_names}
for train_idx, valid_idx in goal_folds.split(goal_data, goal_data.goals, groups=goal_data.match_id):
    train, valid = goal_data.iloc[train_idx], goal_data.iloc[valid_idx]
    goal_predictions["Training-fold mean"][valid_idx] = train.goals.mean()
    goal_predictions["Raw xG predictor"][valid_idx] = valid.xg.clip(lower=1e-8)
    for model_name, features in goal_model_features.items():
        model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.1, max_iter=1000))
        model.fit(train[features], train.goals)
        goal_predictions[model_name][valid_idx] = model.predict(valid[features]).clip(min=1e-8)
if any(np.isnan(prediction).any() for prediction in goal_predictions.values()):
    raise ValueError("Grouped cross-validation did not produce an out-of-fold prediction for every row.")
goal_scores = []
for name, predicted in goal_predictions.items():
    goal_scores.append({
        "model": name,
        "mae": mean_absolute_error(goal_data.goals, predicted),
        "rmse": np.sqrt(np.mean((goal_data.goals - predicted) ** 2)),
        "mean_poisson_deviance": mean_poisson_deviance(goal_data.goals, predicted),
        "mean_prediction": predicted.mean(),
    })
goal_scores = pd.DataFrame(goal_scores).sort_values("mean_poisson_deviance")
display(goal_scores.round(4))
""")
md("""### Takeaway

Lower MAE, RMSE, and Poisson deviance indicate better out-of-fold predictions. The direct xG row is the key benchmark: if a fitted Poisson model does not consistently improve these losses over raw xG, recalibration has not demonstrated added value. There are 208 team-match rows but only 104 independent match clusters.""")

md("""We quantify whether each Poisson recalibration improves on raw xG by bootstrapping whole matches, never individual team rows. The paired intervals show uncertainty in changes to MAE and Poisson deviance; negative differences favor the Poisson model.""")
code("""from scipy.special import xlogy

observed_goals = goal_data.goals.to_numpy()
goal_error_by_match = pd.DataFrame({"match_id": goal_data.match_id})
for name, predicted in goal_predictions.items():
    goal_error_by_match[f"{name}_mae"] = np.abs(observed_goals - predicted)
    goal_error_by_match[f"{name}_deviance"] = 2 * (
        xlogy(observed_goals, observed_goals.clip(min=1e-8) / predicted) -
        (observed_goals - predicted)
    )
goal_match_errors = goal_error_by_match.groupby("match_id").mean()
bootstrap_match_indices = rng.integers(
    0, len(goal_match_errors), size=(2000, len(goal_match_errors)))
comparison_rows = []
for name in goal_model_features:
    mae_delta = (goal_match_errors[f"{name}_mae"].to_numpy()[bootstrap_match_indices].mean(axis=1) -
                 goal_match_errors["Raw xG predictor_mae"].to_numpy()[bootstrap_match_indices].mean(axis=1))
    deviance_delta = (goal_match_errors[f"{name}_deviance"].to_numpy()[bootstrap_match_indices].mean(axis=1) -
                      goal_match_errors["Raw xG predictor_deviance"].to_numpy()[bootstrap_match_indices].mean(axis=1))
    comparison_rows.append({
        "model": name,
        "delta_mae_vs_raw_xg": mae_delta.mean(),
        "mae_delta_ci95_low": np.quantile(mae_delta, .025),
        "mae_delta_ci95_high": np.quantile(mae_delta, .975),
        "delta_deviance_vs_raw_xg": deviance_delta.mean(),
        "deviance_delta_ci95_low": np.quantile(deviance_delta, .025),
        "deviance_delta_ci95_high": np.quantile(deviance_delta, .975),
    })
goal_xg_comparison = pd.DataFrame(comparison_rows)
display(goal_xg_comparison.round(4))
raw_xg_scores = goal_scores.set_index("model").loc["Raw xG predictor"]
reliable_improvements = goal_xg_comparison.loc[
    goal_xg_comparison.mae_delta_ci95_high.lt(0) &
    goal_xg_comparison.deviance_delta_ci95_high.lt(0), "model"
].tolist()
if reliable_improvements:
    verdict = "Match-clustered intervals support improvement over raw xG for: " + ", ".join(reliable_improvements)
else:
    verdict = "Neither Poisson model demonstrates a reliable improvement over raw xG on both error measures."
print(
    f"Lowest grouped-CV losses: {goal_scores.iloc[0].model} "
    f"(MAE {goal_scores.iloc[0].mae:.3f}; Poisson deviance "
    f"{goal_scores.iloc[0].mean_poisson_deviance:.3f}). "
    f"Raw xG: MAE {raw_xg_scores.mae:.3f}; Poisson deviance "
    f"{raw_xg_scores.mean_poisson_deviance:.3f}. {verdict}"
)
""")
md("""### Takeaway

Intervals spanning zero do not show a reliable improvement over raw xG in this one tournament. Match-level resampling respects the paired team rows but cannot overcome the small sample or guarantee generalization to other competitions.""")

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

md("""We refit both xG Poisson models on all 208 team-match rows and report their in-sample fit alongside the grouped out-of-fold errors above. These fit statistics describe the available sample and are not estimates of future-tournament performance. The fitted models are saved for reproducibility.""")
code("""fitted_goal_models = {}
goal_fit_rows = []
for model_name, features in goal_model_features.items():
    model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.1, max_iter=1000))
    model.fit(goal_data[features], goal_data.goals)
    fitted_goal_models[model_name] = model
    in_sample_prediction = model.predict(goal_data[features]).clip(min=1e-8)
    regressor = model.named_steps["poissonregressor"]
    goal_fit_rows.append({
        "model": model_name,
        "training_rows": len(goal_data),
        "in_sample_poisson_deviance": mean_poisson_deviance(goal_data.goals, in_sample_prediction),
        "in_sample_deviance_explained": model.score(goal_data[features], goal_data.goals),
        "standardized_xg_coefficient": regressor.coef_[0],
        "home_status_coefficient": regressor.coef_[1] if len(features) > 1 else np.nan,
    })
goal_fit_summary = pd.DataFrame(goal_fit_rows)
display(goal_fit_summary.round(4))
joblib.dump(fitted_goal_models, MODELS_DIR / "06_poisson_goal_models.joblib")
print("Saved the fitted xG-based Poisson models to outputs/models/.")
""")
md("""### Takeaway

In-sample deviance explained is optimistic because the models saw these rows during fitting; grouped out-of-fold errors are the relevant comparison. xG is an input feature, so a good score is not independent validation of xG quality, and no model here can establish causal effects.""")

md("""## 3. Player-rate clusters

We calculate per-90 rates for goals, assists, and cards from recorded player statistics. `shots` and `shots_on_target` are entirely empty in this file and are explicitly excluded. Players with at least 300 recorded minutes enter clustering; missing rate values are imputed within position before scaling, and position is encoded as a categorical feature.""")
code("""candidate_rate_fields = ["goals", "assists", "shots", "shots_on_target", "yellow_cards", "red_cards"]
for col in candidate_rate_fields + ["minutes_played"]:
    players[col] = pd.to_numeric(players[col], errors="coerce")
rate_fields = [col for col in candidate_rate_fields if players[col].notna().any()]
excluded_empty_fields = [col for col in candidate_rate_fields if col not in rate_fields]
if not rate_fields:
    raise ValueError("No player rate fields contain usable values.")
players["position"] = players.position.fillna("Unknown").astype(str).str.upper().str.strip()
player_cluster = players.loc[players.minutes_played.ge(300)].copy()
player_cluster["position"] = player_cluster.position.replace({
    "D": "DEF", "DF": "DEF", "M": "MID", "MF": "MID", "F": "FWD", "FW": "FWD"
})
per90_columns = []
for col in rate_fields:
    rate_col = f"{col}_per90"
    player_cluster[rate_col] = player_cluster[col] / player_cluster.minutes_played * 90
    per90_columns.append(rate_col)
for col in per90_columns:
    player_cluster[col] = player_cluster.groupby("position")[col].transform(
        lambda values: values.fillna(values.median())
    )
player_cluster[per90_columns] = player_cluster[per90_columns].fillna(
    player_cluster[per90_columns].median()
)
missing_rate_summary = pd.DataFrame({
    "stat": rate_fields + excluded_empty_fields,
    "source_missing_count": [players[c].isna().sum() for c in rate_fields + excluded_empty_fields],
    "clustering_decision": ["Included" for _ in rate_fields] + ["Excluded: entirely missing" for _ in excluded_empty_fields],
    "missing_rate_count_among_eligible": [
        player_cluster[f"{c}_per90"].isna().sum() for c in rate_fields
    ] + [len(player_cluster) for _ in excluded_empty_fields],
    "eligible_players": len(player_cluster),
})
display(missing_rate_summary)
""")
md("""### Takeaway

The missing-rate table distinguishes absent statistics from a true recorded zero. Position-specific median imputation is a modeling convenience; the original coverage gaps remain visible and clusters should be treated as exploratory summaries.""")

md("""We transform numeric rates and one-hot encoded position, then compare K-means solutions from two through six clusters using silhouette score. We choose the tested k with the highest score; a higher score means tighter, better-separated groups under this chosen representation, not proof that player roles are naturally discrete.""")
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
joblib.dump(
    {"preprocessor": player_preprocessor, "clusterer": player_kmeans},
    MODELS_DIR / "06_player_rate_clusters.joblib",
)
""")
md("""### Takeaway

We select the cluster count with the highest silhouette score among the tested values, not by inspecting which choice makes the most attractive story. Neighboring k values may be nearly tied, so the chosen solution is one defensible summary rather than a definitive taxonomy.""")

md("""We summarize each group with its most common position, player count, median minutes, and median per-90 output. These summaries help translate numeric clusters into plain-language styles without using player names to construct any join.""")
code("""player_cluster_profile = player_cluster.groupby("cluster").agg(
    players=("player_id", "size"),
    common_position=("position", lambda s: s.mode().iloc[0]),
    position_mix=("position", lambda s: ", ".join(
        f"{position}: {count}" for position, count in s.value_counts().items()
    )),
    median_minutes=("minutes_played", "median"),
    **{f"median_{c}": (c, "median") for c in per90_columns},
).reset_index()
global_rate_medians = player_cluster[per90_columns].median()

def describe_player_cluster(row):
    profile = player_cluster_profile.loc[player_cluster_profile.cluster.eq(row.cluster)].iloc[0]
    red_cards_above = profile.get("median_red_cards_per90", 0) > global_rate_medians.get("red_cards_per90", 0)
    yellow_cards_above = profile.get("median_yellow_cards_per90", 0) > global_rate_medians.get("yellow_cards_per90", 0)
    if red_cards_above or yellow_cards_above:
        output = "a small group with elevated card rates"
    else:
        output = "a broad low-event group with zero median goals, assists, and cards per 90"
    return f"{output}. Position counts: {profile.position_mix}."

player_cluster_profile["plain_language_profile"] = player_cluster_profile.apply(
    describe_player_cluster, axis=1
)
display(player_cluster_profile.round(3))
""")
md("""### Takeaway

The profile text compares each cluster with the eligible-player median, giving a concise role and output description. Per-90 rates do not measure tactical quality and can still reflect team and opponent differences; clusters are exploratory groupings, not player rankings.""")

md("""A position-colored scatter plot shows the learned clusters in goals and assists per 90 minutes. The plot is a projection of a higher-dimensional solution, so apparent overlap here does not mean the fitted clusters are identical.""")
code("""fig, ax = plt.subplots(figsize=(8, 6))
for position, subset in player_cluster.groupby("position"):
    ax.scatter(subset["assists_per90"], subset["goals_per90"], c=subset["cluster"],
               cmap="tab10", alpha=0.62, label=position, s=24)
label_axes(ax, f"Player clusters by per-90 attacking rates (k={best_player_k})",
           "Assists per 90 minutes", "Goals per 90 minutes")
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
team_preprocessor = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
team_matrix = team_preprocessor.fit_transform(team_profiles[team_features])
team_k_scores = []
for k in range(2, 7):
    candidate = KMeans(n_clusters=k, n_init=20, random_state=SEED)
    labels = candidate.fit_predict(team_matrix)
    team_k_scores.append({"k": k, "silhouette": silhouette_score(team_matrix, labels)})
team_k_scores = pd.DataFrame(team_k_scores)
best_team_k = int(team_k_scores.loc[team_k_scores.silhouette.idxmax(), "k"])
team_kmeans = KMeans(n_clusters=best_team_k, n_init=20, random_state=SEED)
team_profiles["cluster"] = team_kmeans.fit_predict(team_matrix)
joblib.dump(
    {"preprocessor": team_preprocessor, "clusterer": team_kmeans, "features": team_features},
    MODELS_DIR / "06_team_style_clusters.joblib",
)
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

We screen matches on goals, xG, shots, possession imbalance, and discipline using median/MAD robust z-scores. A match is flagged when its largest absolute robust z-score reaches 3.5; the table gives the actual feature value, whether it is unusually high or low, and the robust score so the trigger is interpretable.""")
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
match_summary["reason_value"] = [
    match_summary.loc[index, feature] for index, feature in match_summary.reason.items()
]
match_medians = match_summary[match_anomaly_features].median()
match_summary["reason_direction"] = np.where(
    match_summary.reason_value.ge(match_summary.reason.map(match_medians)), "high", "low"
)
match_summary["why_flagged"] = [
    f"{feature} is unusually {direction} ({value:g}; |robust z|={score:.1f})"
    for feature, direction, value, score in zip(
        match_summary.reason, match_summary.reason_direction,
        match_summary.reason_value, match_summary.max_abs_robust_z
    )
]
match_anomalies = match_summary.loc[match_summary.max_abs_robust_z.ge(3.5)].sort_values(
    "max_abs_robust_z", ascending=False)
match_anomalies = id_join(match_anomalies, matches[["match_id", "home_team_id", "away_team_id",
    "home_score", "away_score", "stage_id"]], on="match_id", validate="one_to_one")
match_anomalies = id_join(match_anomalies, stages, on="stage_id", validate="many_to_one")
display(match_anomalies[["match_id", "stage_name", "home_score", "away_score", "total_xg",
                         "total_shots", "why_flagged"]])
""")
md("""### Takeaway

The explanation identifies which measurement crossed the screening threshold and in which direction. Robust z-scores identify statistical extremity, not data errors or misconduct; with only 104 matches, the median and MAD are themselves uncertain.""")

md("""We apply the same screening idea to eligible player rates, calculating robust deviations within position so goalkeepers are not compared directly with forwards. We join roster context by `player_id` only and display the highest-scoring flags with the feature that triggered them.""")
code("""player_rate_frame = player_cluster[per90_columns].copy()
player_robust_z = pd.DataFrame(index=player_cluster.index, columns=per90_columns, dtype=float)
for position, indexes in player_cluster.groupby("position").groups.items():
    player_robust_z.loc[indexes] = robust_scores(player_rate_frame.loc[indexes])
player_robust_z = player_robust_z.abs()
player_cluster["max_abs_robust_z"] = player_robust_z.max(axis=1)
player_cluster["reason"] = player_robust_z.idxmax(axis=1)
player_cluster["reason_value"] = [
    player_cluster.loc[index, feature] for index, feature in player_cluster.reason.items()
]
player_position_medians = player_cluster.groupby("position")[per90_columns].median()
player_cluster["reason_direction"] = [
    "high" if value >= player_position_medians.loc[position, feature] else "low"
    for position, feature, value in zip(
        player_cluster.position, player_cluster.reason, player_cluster.reason_value
    )
]
player_cluster["why_flagged"] = [
    f"{feature} is unusually {direction} ({value:.2f} per 90; |robust z|={score:.1f})"
    for feature, direction, value, score in zip(
        player_cluster.reason, player_cluster.reason_direction,
        player_cluster.reason_value, player_cluster.max_abs_robust_z
    )
]
player_anomalies = player_cluster.loc[player_cluster.max_abs_robust_z.ge(3.5)].copy()
player_anomalies = id_join(player_anomalies, roster[["player_id", "player_name", "team_id"]],
                           on="player_id", validate="one_to_one", suffixes=("", "_roster"))
player_anomalies = id_join(player_anomalies, teams[["team_id", "team_name"]],
                           on="team_id", validate="many_to_one")
display(player_anomalies.sort_values("max_abs_robust_z", ascending=False)[
    ["player_name", "team_name", "position", "minutes_played", "why_flagged",
     *per90_columns]].head(20).round(3))
""")
md("""### Takeaway

The explanation identifies the player rate and whether it is high or low compared with same-position peers. Flags are not claims of exceptional ability or suspicious conduct; the minutes cutoff and position-specific screening reduce but do not eliminate small-sample and role-comparability problems.""")

md("""## 6. Explainability for notebook 05's selected classifier

We load the classifier saved by notebook 05 and rebuild exactly the same nine pre-match differential features and after-extra-time scoreline labels. The 32 knockout matches are the held-out explanation set; they were not used to fit this saved group-stage model. Permutation importance and SHAP describe model behavior, not causal effects.""")
code("""import importlib.util

classifier_features = load_csv("match_prediction_features_X.csv")
classifier_targets = load_csv("match_prediction_targets_y.csv")[["match_id", "match_result"]]
if classifier_features.match_id.duplicated().any() or classifier_targets.match_id.duplicated().any():
    raise ValueError("Classifier features and targets must have unique match IDs.")
required_classifier_fields = [
    "home_elo", "away_elo", "home_fifa_rank", "away_fifa_rank",
    "home_squad_total_value_eur", "away_squad_total_value_eur",
    "home_is_host", "away_is_host", "home_rest_days", "away_rest_days",
    "home_squad_avg_age", "away_squad_avg_age", "home_squad_total_caps", "away_squad_total_caps",
    "venue_elevation_meters", "referee_avg_cards",
]
missing_classifier_fields = sorted(set(required_classifier_fields) - set(classifier_features.columns))
if missing_classifier_fields:
    raise KeyError(f"Notebook 05 classifier inputs are missing: {missing_classifier_fields}")

def as_indicator(series):
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes"]).astype(float)

X_classifier = pd.DataFrame({
    "elo_difference": classifier_features.home_elo - classifier_features.away_elo,
    "fifa_strength_difference": classifier_features.away_fifa_rank - classifier_features.home_fifa_rank,
    "log_squad_value_ratio": np.log(
        classifier_features.home_squad_total_value_eur.clip(lower=1) /
        classifier_features.away_squad_total_value_eur.clip(lower=1)
    ),
    "host_status_difference": as_indicator(classifier_features.home_is_host) -
        as_indicator(classifier_features.away_is_host),
    "rest_days_difference": classifier_features.home_rest_days - classifier_features.away_rest_days,
    "squad_age_difference": classifier_features.home_squad_avg_age - classifier_features.away_squad_avg_age,
    "squad_caps_difference": classifier_features.home_squad_total_caps -
        classifier_features.away_squad_total_caps,
    "venue_elevation_meters": classifier_features.venue_elevation_meters,
    "referee_avg_cards": classifier_features.referee_avg_cards,
}, index=classifier_features.match_id)
classifier_label = classifier_targets.set_index("match_id").loc[X_classifier.index, "match_result"]
stage_by_match = matches.set_index("match_id")["stage_id"].reindex(X_classifier.index)
if stage_by_match.isna().any():
    raise ValueError("Some classifier feature match IDs are absent from matches.csv.")
knockout_ids = stage_by_match.index[stage_by_match.ne(1)]
X_knockout, y_knockout = X_classifier.loc[knockout_ids], classifier_label.loc[knockout_ids]
if len(knockout_ids) != 32:
    raise ValueError(f"Expected 32 knockout holdout matches from notebook 05; found {len(knockout_ids)}.")

classifier_path = MODELS_DIR / "05_best_classifier_group_train.joblib"
if not classifier_path.is_file():
    raise FileNotFoundError(
        f"Run notebook 05 first to create its selected classifier: {classifier_path}"
    )
best_classifier = joblib.load(classifier_path)
classifier_step = best_classifier.named_steps.get("classifier")
if classifier_step is None or classifier_step.n_features_in_ != X_classifier.shape[1]:
    raise ValueError("The saved notebook 05 classifier does not match the nine rebuilt features.")
print(
    f"Loaded {type(classifier_step).__name__}; "
    f"{len(X_classifier)} matches total, {len(X_knockout)} knockout explanation matches."
)
""")
md("""### Takeaway

The saved estimator and nine feature columns were checked against notebook 05's model contract, and only the knockout holdout is used for explanations. If the classifier artifact is missing or incompatible, this cell stops rather than substituting a different model.""")

md("""We permute one feature at a time and measure the resulting change in held-out log-loss. Positive values mean shuffling worsened the selected classifier's probabilities; with just 32 knockout fixtures, the ranking can be unstable.""")
code("""permutation = permutation_importance(
    best_classifier, X_knockout, y_knockout, scoring="neg_log_loss",
    n_repeats=50, random_state=SEED, n_jobs=1,
)
permutation_table = pd.DataFrame({
    "feature": X_classifier.columns,
    "mean_increase_in_log_loss": permutation.importances_mean,
    "sd_increase_in_log_loss": permutation.importances_std,
}).sort_values("mean_increase_in_log_loss", ascending=False)
display(permutation_table.round(4))
fig, ax = plt.subplots(figsize=(8, 5))
ordered_importance = permutation_table.sort_values("mean_increase_in_log_loss")
ax.barh(ordered_importance.feature, ordered_importance.mean_increase_in_log_loss,
        xerr=ordered_importance.sd_increase_in_log_loss, color="#277da1", alpha=0.85)
label_axes(ax, "Permutation importance: notebook 05 classifier",
           "Increase in knockout log-loss after shuffling", "Pre-match feature")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "06_classifier_permutation_importance.png", dpi=160, bbox_inches="tight")
plt.show()
plt.close(fig)
""")
md("""### Takeaway

Features whose shuffling raises log-loss were useful to this fitted classifier on this particular holdout. The uncertainty bars are permutation variability, not confidence intervals across tournaments; correlated inputs can divide or mask importance.""")

md("""We use SHAP's permutation explainer with a fixed sample of group-stage rows as background and up to eight knockout examples. This explains changes in the saved classifier's class probabilities; it is computationally small here, but the result is still sensitive to the background and tiny holdout.""")
code("""shap_available = importlib.util.find_spec("shap") is not None
if not shap_available:
    raise ImportError("SHAP is required for this requested analysis; install the project's shap dependency.")
import shap

background_ids = stage_by_match.index[stage_by_match.eq(1)]
background = X_classifier.loc[background_ids].sample(
    min(24, len(background_ids)), random_state=SEED
)
explain_rows = X_knockout.sample(min(8, len(X_knockout)), random_state=SEED)
explainer = shap.Explainer(
    best_classifier.predict_proba,
    shap.maskers.Independent(background),
    algorithm="permutation",
)
shap_values = explainer(explain_rows, max_evals=2 * X_classifier.shape[1] + 1)
raw_shap_values = np.asarray(shap_values.values)
if raw_shap_values.ndim == 3:
    mean_abs_shap = np.abs(raw_shap_values).mean(axis=(0, 2))
elif raw_shap_values.ndim == 2:
    mean_abs_shap = np.abs(raw_shap_values).mean(axis=0)
else:
    raise ValueError(f"Unexpected SHAP output dimensions: {raw_shap_values.shape}")
shap_summary = pd.DataFrame({
    "feature": X_classifier.columns,
    "mean_absolute_shap_probability": mean_abs_shap,
}).sort_values("mean_absolute_shap_probability", ascending=False)
display(shap_summary.round(5))
""")
md("""### Takeaway

Mean absolute SHAP values summarize how much each input moved predicted class probabilities in the explained rows. They do not measure causal influence or predictive reliability, and eight examples from a 32-match holdout are too few for stable rankings.""")

md("""We plot the same SHAP summary so the scale and relative contribution of each pre-match feature are easy to compare. The figure is saved with the notebook outputs.""")
code("""plot_shap = shap_summary.sort_values("mean_absolute_shap_probability")
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(plot_shap.feature, plot_shap.mean_absolute_shap_probability, color="#6a4c93")
label_axes(ax, "Mean absolute SHAP values: notebook 05 classifier",
           "Mean absolute contribution to class probability", "Pre-match feature")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "06_classifier_shap_importance.png", dpi=160, bbox_inches="tight")
plt.show()
plt.close(fig)
""")
md("""### Takeaway

The SHAP chart is an explanation of the fitted classifier's probability outputs under this specific background. It should be read alongside the permutation results and notebook 05's weak-sample-size caveats, never as a causal ranking.""")

md("""## Model limitations and failure modes

- **Goals:** only 104 independent matches support grouped validation. xG is an input and benchmark, not an independently verified truth; Poisson assumes conditional mean/variance equality and may understate over-dispersion. Extra-time exposure and data-generation choices are not modeled.
- **Player clusters:** the 300-minute threshold excludes substitutes and low-minute players; per-90 rates can be noisy even above it. Shots and shots on target are completely absent, and the clusters depend on coding, scaling, position mix, and the chosen k.
- **Team clusters:** profiles aggregate a single tournament with uneven match counts. Finalists get more observations, and clustering uses full-tournament data, so it is descriptive, not a pre-tournament classifier.
- **Anomalies:** robust z-scores flag rarity, not mistakes. A genuine exceptional performance can be flagged, and changing the feature set or 3.5 threshold changes the list.
- **Classifier explanations:** notebook 05's best model is trained on group-stage data and explained on only 32 knockout matches. Permutation ranks and SHAP values are unstable at this size, depend on the feature set/background, and do not establish causes.

All reported patterns are exploratory; 104 matches are not enough to claim stable tournament-wide laws.""")

md("""## Summary and what's next

This notebook compares grouped-fold Poisson goal forecasts with both raw xG and a training-fold mean, reports fit and out-of-fold error, and uses match-level bootstrap intervals to test whether Poisson recalibration reliably improves on xG. It clusters eligible player rates and team styles using silhouette-selected k, describes player groups in plain language, identifies the champion/finalists from the recorded final, screens match/player anomalies with explicit reasons, and explains notebook 05's selected classifier using permutation importance and SHAP. The evidence is limited by 104 matches, entirely missing player shot fields, unequal team exposure, and the small knockout holdout. Notebook 07 simulates title odds and consolidates project findings and limitations.""")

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
