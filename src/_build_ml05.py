import json
from pathlib import Path

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(True)})


md("""# 05 — Match outcome modeling

**Purpose.** Build leakage-aware home/draw/away classifiers, compare them to simple baselines, and test whether the dataset supports useful out-of-sample prediction.

**Inputs.** Curated pre-match feature file `match_prediction_features_X.csv`, target file `match_prediction_targets_y.csv`, match results, and match events.

**Questions answered.** Do logistic regression, random forest, or gradient boosting beat majority, higher-Elo, and higher-market-value baselines? How do they perform when trained on group matches and tested on knockout matches, and under repeated stratified cross-validation? Is a post-extra-time/shootout outcome a sound target, and how does regulation-time prediction differ? Which features matter under permutation importance and SHAP?

**Assumptions and cautions.** Labels `H`, `D`, `A` describe the recorded score after extra time when applicable. Penalty shootouts do not change the scoreline target, so penalty-decided matches remain draws; this target is not the tournament winner. A regulation-time target is reconstructed from integer-minute goal events through minute 90. Models use only a small, pre-match feature set; rolling in-tournament summaries are excluded because their time windows cannot be independently verified. Results from 104 matches are exploratory, and the 32-match knockout holdout is very small.
""")
md("""## 1. Load features and verify the outcome target

The feature and target tables are joined only on `match_id`. We independently derive the recorded scoreline outcome after extra time, without adding shootout scores, to check that the provided target labels are consistent before modeling.""")
code("""from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from src.data_utils import FIGURES_DIR, MODELS_DIR, label_axes, load_csv, prepare_output_dirs

SEED = 2026
rng = np.random.default_rng(SEED)
prepare_output_dirs()
raw_features = load_csv("match_prediction_features_X.csv")
targets = load_csv("match_prediction_targets_y.csv")[["match_id", "match_result"]]
matches = load_csv("matches.csv")
events = load_csv("match_events.csv")
if raw_features.match_id.duplicated().any() or targets.match_id.duplicated().any():
    raise ValueError("match_id must be unique in both feature and target tables.")
data = raw_features.merge(targets, on="match_id", validate="one_to_one")
CLASS_ORDER = ["A", "D", "H"]

def result_label(row):
    if row.home_score > row.away_score:
        return "H"
    if row.home_score < row.away_score:
        return "A"
    return "D"

truth_check = matches[["match_id", "home_score", "away_score", "result_type",
                       "home_penalty_score", "away_penalty_score"]].copy()
truth_check["derived_label"] = truth_check.apply(result_label, axis=1)
truth_check = truth_check.merge(targets, on="match_id", validate="one_to_one")
label_disagreements = truth_check[truth_check.derived_label != truth_check.match_result]
if not label_disagreements.empty:
    raise ValueError(f"Target labels disagree with recorded scoreline for {len(label_disagreements)} matches.")
display(pd.DataFrame([{
    "matches": len(truth_check), "target_labels": sorted(truth_check.match_result.unique()),
    "label_disagreements": len(label_disagreements),
}]))
""")
md("""### Takeaway

The target is the recorded match score after extra time, not the shootout winner. Penalty-decided matches remain draws because shootout goals are excluded from the scoreline; any disagreement between supplied labels and independently derived scoreline outcomes must be zero before continuing.""")
md("""We summarize labels by result type to make explicit how regular-time, extra-time, and penalty-decided matches are represented. `AET` uses the recorded extra-time score; `Penalties` remains a draw because the shootout does not change the match score.""")
code("""target_by_type = matches[["match_id", "result_type"]].merge(targets, on="match_id", validate="one_to_one")
display(pd.crosstab(target_by_type.result_type, target_by_type.match_result, margins=True))
""")
md("""### Takeaway

This target predicts the match scoreline result after extra time; it does not predict which team wins a penalty shootout. A 90-minute result is a different target and is reconstructed later in this notebook.""")
md("""## 2. Leakage audit and conservative feature construction

We inspect available fields for direct outcome leakage and keep only features that plausibly exist before kickoff: Elo, FIFA ranking, squad age/caps/value, host status, rest days, venue elevation, and referee card tendency. Match identifiers, names, date/stage fields, result labels, scores, xG, and in-tournament rolling summaries are excluded.""")
code("""forbidden_tokens = ["match_result", "home_score", "away_score", "home_xg", "away_xg", "total_goals", "target"]
leakage_columns = [c for c in raw_features.columns if any(token in c.lower() for token in forbidden_tokens)]
excluded_rollups = [c for c in raw_features.columns if "prev_avg" in c.lower()]
feature_manifest = pd.DataFrame([
    {"field_group": "Direct target/result fields", "fields_found": leakage_columns,
     "decision": "Excluded from model matrix; target is loaded from a separate table."},
    {"field_group": "Rolling previous-match averages", "fields_found": excluded_rollups,
     "decision": "Excluded because lookback timing is not independently documented."},
    {"field_group": "Identifiers and descriptive names", "fields_found": [c for c in raw_features if c.endswith("_id") or c.endswith("_name") or c in ["date", "kickoff_time_utc"]],
     "decision": "Excluded to prevent identity memorization and avoid non-numeric metadata."},
])
display(feature_manifest)
""")
md("""### Takeaway

The curated feature file contains no direct result column, but the companion feature file does. Rolling averages may be legitimate pre-match inputs, yet their construction time is unverifiable; excluding them is the conservative choice. Static pre-match features still rely on dataset provenance.""")
md("""We form a compact numeric design matrix from approved pre-match features. Differences orient comparative variables toward the home side; market values use a log ratio to reduce skew. All transformations are performed before fitting, with imputation and scaling inside model pipelines.""")
code("""required = [
    "home_elo", "away_elo", "home_fifa_rank", "away_fifa_rank",
    "home_squad_total_value_eur", "away_squad_total_value_eur",
    "home_is_host", "away_is_host", "home_rest_days", "away_rest_days",
    "home_squad_avg_age", "away_squad_avg_age", "home_squad_total_caps", "away_squad_total_caps",
    "venue_elevation_meters", "referee_avg_cards",
]
missing = sorted(set(required) - set(raw_features.columns))
if missing:
    raise KeyError(f"Required pre-match fields are missing: {missing}")
def as_indicator(series):
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes"]).astype(float)

X = pd.DataFrame({
    "elo_difference": raw_features.home_elo - raw_features.away_elo,
    "fifa_strength_difference": raw_features.away_fifa_rank - raw_features.home_fifa_rank,
    "log_squad_value_ratio": np.log(raw_features.home_squad_total_value_eur.clip(lower=1) /
                                    raw_features.away_squad_total_value_eur.clip(lower=1)),
    "host_status_difference": as_indicator(raw_features.home_is_host) - as_indicator(raw_features.away_is_host),
    "rest_days_difference": raw_features.home_rest_days - raw_features.away_rest_days,
    "squad_age_difference": raw_features.home_squad_avg_age - raw_features.away_squad_avg_age,
    "squad_caps_difference": raw_features.home_squad_total_caps - raw_features.away_squad_total_caps,
    "venue_elevation_meters": raw_features.venue_elevation_meters,
    "referee_avg_cards": raw_features.referee_avg_cards,
}, index=raw_features.match_id)
y = data.set_index("match_id").loc[X.index, "match_result"]
if not set(y.unique()).issubset(CLASS_ORDER):
    raise ValueError(f"Unexpected target labels: {sorted(set(y.unique()) - set(CLASS_ORDER))}")
display(pd.DataFrame({"feature": X.columns, "missing_values": X.isna().sum().values,
                      "minimum": X.min().values, "maximum": X.max().values}))
""")
md("""### Takeaway

This deliberately small feature set favors pre-match validity over maximizing signal. Differential features reduce redundant home/away columns; IDs, team names, in-match stats, xG, and all target-derived fields are absent.""")
md("""## 3. Define simple baselines and classifiers

The majority baseline learns the most frequent label from the training fold. Elo and squad-value baselines predict the side with the higher pre-match rating/value and do not use fitted parameters. The three classifiers use imputation in pipelines; logistic regression also standardizes features.""")
code("""def make_model(name):
    if name == "Logistic regression":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=0.3, max_iter=3000, random_state=SEED)),
        ])
    if name == "Random forest":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)),
        ])
    if name == "Gradient boosting":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", GradientBoostingClassifier(n_estimators=100, learning_rate=0.03,
                max_depth=2, random_state=SEED)),
        ])
    raise ValueError(f"Unknown model: {name}")

MODEL_NAMES = ["Logistic regression", "Random forest", "Gradient boosting"]

def simple_baselines(train_ids, test_ids, train_y):
    majority = train_y.mode().iloc[0]
    return {
        "Majority class": np.repeat(majority, len(test_ids)),
        "Higher Elo wins": np.where(
            raw_features.set_index("match_id").loc[test_ids, "home_elo"] >
            raw_features.set_index("match_id").loc[test_ids, "away_elo"], "H",
            np.where(raw_features.set_index("match_id").loc[test_ids, "home_elo"] <
                     raw_features.set_index("match_id").loc[test_ids, "away_elo"], "A", "D")),
        "Higher market value wins": np.where(
            raw_features.set_index("match_id").loc[test_ids, "home_squad_total_value_eur"] >
            raw_features.set_index("match_id").loc[test_ids, "away_squad_total_value_eur"], "H",
            np.where(raw_features.set_index("match_id").loc[test_ids, "home_squad_total_value_eur"] <
                     raw_features.set_index("match_id").loc[test_ids, "away_squad_total_value_eur"], "A", "D")),
    }

def multiclass_brier(y_true, probabilities):
    actual = np.column_stack([(np.asarray(y_true) == label).astype(float) for label in CLASS_ORDER])
    return np.mean(np.sum((probabilities - actual) ** 2, axis=1))

def ordered_probabilities(model, matrix):
    raw = model.predict_proba(matrix)
    classes = model.named_steps["classifier"].classes_
    aligned = np.zeros((len(matrix), len(CLASS_ORDER)))
    for j, label in enumerate(classes):
        aligned[:, CLASS_ORDER.index(label)] = raw[:, j]
    return aligned

print("Model classes:", MODEL_NAMES, "and baselines: majority, higher Elo, higher market value.")
""")
md("""### Takeaway

Baselines provide a minimum standard. A more complex model is not useful unless it beats them by a meaningful margin and improves probability quality without relying on target leakage.""")
md("""## 4. Temporal split: group stage training, knockout testing

The requested time-like split trains on all 72 group-stage games and tests on 32 knockout games. This is a genuine stage holdout, though not a full chronological split between independent tournaments.""")
code("""stage_lookup = matches.set_index("match_id")["stage_id"]
train_ids = stage_lookup[stage_lookup.eq(1)].index
test_ids = stage_lookup[~stage_lookup.eq(1)].index
X_train, X_test = X.loc[train_ids], X.loc[test_ids]
y_train, y_test = y.loc[train_ids], y.loc[test_ids]
print("Train matches:", len(train_ids), "Knockout test matches:", len(test_ids))
display(pd.DataFrame({"split": ["Group train", "Knockout test"],
                      "matches": [len(y_train), len(y_test)],
                      "class_counts": [y_train.value_counts().to_dict(), y_test.value_counts().to_dict()]}))
""")
md("""### Takeaway

The knockout test set contains only 32 matches, so one prediction changes accuracy by 3.125 percentage points. Treat small accuracy gaps as noise unless paired uncertainty intervals show a clear, practically meaningful difference.""")
md("""We fit the three classifiers on group-stage data only. Hard-label baselines have no calibrated probabilities; their log-loss is therefore reported as not applicable, while deterministic Brier scores are still defined.""")
code("""temporal_predictions = simple_baselines(train_ids, test_ids, y_train)
temporal_probabilities = {}
fitted_models = {}
for name in MODEL_NAMES:
    estimator = make_model(name)
    estimator.fit(X_train, y_train)
    fitted_models[name] = estimator
    temporal_predictions[name] = estimator.predict(X_test)
    temporal_probabilities[name] = ordered_probabilities(estimator, X_test)
""")
md("""### Takeaway

All preprocessing is fitted within the group-stage training subset. The holdout remains unseen during fitting; it is reserved for the requested stage-transfer assessment.""")
md("""We evaluate accuracy, log-loss, and multiclass Brier score for probabilistic models. For hard baselines, log-loss is marked N/A rather than assigning arbitrary confidence to deterministic predictions.""")
code("""def one_hot_probabilities(predictions):
    return np.column_stack([(np.asarray(predictions) == label).astype(float) for label in CLASS_ORDER])

temporal_rows = []
for name, pred in temporal_predictions.items():
    if name in temporal_probabilities:
        proba = temporal_probabilities[name]
        ll = log_loss(y_test, proba, labels=CLASS_ORDER)
    else:
        proba = one_hot_probabilities(pred)
        ll = np.nan
    temporal_rows.append({"method": name, "accuracy": accuracy_score(y_test, pred),
                          "log_loss": ll, "multiclass_brier": multiclass_brier(y_test, proba)})
temporal_results = pd.DataFrame(temporal_rows).sort_values("accuracy", ascending=False)
display(temporal_results.round(4))
tables_dir = ROOT / "outputs" / "tables"
tables_dir.mkdir(parents=True, exist_ok=True)
temporal_results.to_csv(tables_dir / "05_temporal_results.csv", index=False)
""")
md("""### Takeaway

Accuracy counts winners correctly, while log-loss and Brier score reward calibrated probabilities. Baseline log-loss is N/A because no baseline probability distribution was specified.""")
md("""Bootstrap resampling quantifies uncertainty in holdout accuracy and paired accuracy differences versus the higher-Elo baseline. Resampling is at match level; it does not fix team-level dependence or the small test size.""")
code("""bootstrap_indices = rng.integers(0, len(y_test), size=(5000, len(y_test)))
elo_correct = (temporal_predictions["Higher Elo wins"] == y_test.to_numpy()).astype(int)
uncertainty_rows = []
for name, pred in temporal_predictions.items():
    correct = (pred == y_test.to_numpy()).astype(int)
    boot_acc = correct[bootstrap_indices].mean(axis=1)
    delta = correct - elo_correct
    boot_delta = delta[bootstrap_indices].mean(axis=1)
    uncertainty_rows.append({
        "method": name, "accuracy": correct.mean(),
        "accuracy_ci95_low": np.quantile(boot_acc, .025), "accuracy_ci95_high": np.quantile(boot_acc, .975),
        "delta_vs_elo": delta.mean(), "delta_ci95_low": np.quantile(boot_delta, .025),
        "delta_ci95_high": np.quantile(boot_delta, .975),
    })
uncertainty = pd.DataFrame(uncertainty_rows)
display(uncertainty.round(4))
""")
md("""### Takeaway

If a model's paired accuracy-difference interval versus Elo includes zero, this holdout does not show a reliable accuracy improvement over Elo. With 32 matches, differences smaller than roughly 15–20 percentage points will commonly be hard to distinguish from noise.""")
md("""The confusion matrices for baselines and classifiers make class-specific failures visible. We display all methods for the temporal knockout test, preserving the fixed class order Away, Draw, Home.""")
code("""confusion_tables = {}
for name, pred in temporal_predictions.items():
    confusion_tables[name] = pd.DataFrame(confusion_matrix(y_test, pred, labels=CLASS_ORDER),
                                          index=[f"actual_{c}" for c in CLASS_ORDER],
                                          columns=[f"pred_{c}" for c in CLASS_ORDER])
confusion_summary = pd.concat(confusion_tables, names=["method", "actual_class"])
display(confusion_summary)
""")
md("""### Takeaway

The matrices show which classes each method misses even when overall accuracy is competitive. Draw prediction is especially difficult in a three-class target and should not be collapsed into a correct side-win prediction.""")
md("""For a readable visual reference, we plot the higher-Elo baseline's confusion matrix with labeled axes and counts. Model selection later uses cross-validation, not this holdout chart.""")
code("""fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_test, temporal_predictions["Higher Elo wins"], labels=CLASS_ORDER)
image = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(CLASS_ORDER)), [f"Pred {c}" for c in CLASS_ORDER])
ax.set_yticks(range(len(CLASS_ORDER)), [f"Actual {c}" for c in CLASS_ORDER])
for i in range(len(CLASS_ORDER)):
    for j in range(len(CLASS_ORDER)):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
label_axes(ax, "Higher-Elo baseline confusion matrix (knockout test)", "Predicted result", "Actual result")
fig.colorbar(image, ax=ax, label="Number of matches")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "05_elo_confusion_matrix.png", dpi=160, bbox_inches="tight")
plt.show()
plt.close(fig)
""")
md("""### Takeaway

This chart intentionally shows the higher-Elo baseline as a transparent reference. It is not a claim that Elo is the best model; model selection uses cross-validation below.""")
md("""## 5. Repeated stratified cross-validation

We use repeated 5-fold stratified cross-validation with five repeats across all 104 matches. Pipelines ensure imputation and scaling are fitted only within each training fold. Fold variability is reported, but folds overlap and their scores are not independent confidence intervals.""")
code("""cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
cv_records = []
raw_by_id = raw_features.set_index("match_id")
for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y), start=1):
    train_ids_cv, valid_ids_cv = X.index[train_idx], X.index[valid_idx]
    y_tr, y_va = y.iloc[train_idx], y.iloc[valid_idx]
    baseline_predictions = simple_baselines(train_ids_cv, valid_ids_cv, y_tr)
    for name, pred in baseline_predictions.items():
        cv_records.append({"fold": fold, "method": name,
                           "accuracy": accuracy_score(y_va, pred),
                           "log_loss": np.nan,
                           "brier": multiclass_brier(y_va, one_hot_probabilities(pred))})
    for name in MODEL_NAMES:
        estimator = make_model(name)
        estimator.fit(X.iloc[train_idx], y_tr)
        probabilities = ordered_probabilities(estimator, X.iloc[valid_idx])
        predictions = estimator.predict(X.iloc[valid_idx])
        cv_records.append({"fold": fold, "method": name,
                           "accuracy": accuracy_score(y_va, predictions),
                           "log_loss": log_loss(y_va, probabilities, labels=CLASS_ORDER),
                           "brier": multiclass_brier(y_va, probabilities)})
cv_results = pd.DataFrame(cv_records)
cv_summary = cv_results.groupby("method").agg(
    folds=("fold", "nunique"), mean_accuracy=("accuracy", "mean"), sd_accuracy=("accuracy", "std"),
    mean_log_loss=("log_loss", "mean"), sd_log_loss=("log_loss", "std"),
    mean_brier=("brier", "mean"), sd_brier=("brier", "std")).reset_index()
display(cv_summary.sort_values("mean_log_loss", na_position="last").round(4))
cv_summary.to_csv(tables_dir / "05_cv_summary.csv", index=False)
""")
md("""### Takeaway

Cross-validation tests interpolation among matches from the same tournament, not transfer to a future tournament. Compare model means against all three simple baselines and consider fold-to-fold variability before calling any model useful.""")
md("""We choose the best classifier using mean cross-validated log-loss, a proper probability score. Then we compare each model with the strongest baseline by CV accuracy; this is a descriptive benchmark and does not replace the temporal holdout.""")
code("""model_cv = cv_summary[cv_summary.method.isin(MODEL_NAMES)].sort_values("mean_log_loss")
best_model_name = model_cv.iloc[0].method
baseline_cv = cv_summary[~cv_summary.method.isin(MODEL_NAMES)]
best_baseline_cv_accuracy = baseline_cv.mean_accuracy.max()
best_cv_model_accuracy = cv_summary.loc[cv_summary.method.eq(best_model_name), "mean_accuracy"].iloc[0]
selection_summary = pd.DataFrame([{
    "best_classifier_by_cv_log_loss": best_model_name,
    "classifier_cv_accuracy": best_cv_model_accuracy,
    "best_simple_baseline_cv_accuracy": best_baseline_cv_accuracy,
    "accuracy_margin": best_cv_model_accuracy-best_baseline_cv_accuracy,
    "cv_log_loss": model_cv.iloc[0].mean_log_loss,
}])
display(selection_summary.round(4))
best_model = fitted_models[best_model_name]
joblib.dump(best_model, MODELS_DIR / "05_best_classifier_group_train.joblib")
print("Saved the group-stage-trained selected classifier to outputs/models/.")
""")
md("""### Takeaway

If cross-validated accuracy barely exceeds the best baseline, the model has not demonstrated a meaningful practical gain. Selection by log-loss can favor probability quality even when accuracy is similar.""")
md("""To avoid calling a model useful on a tiny metric difference, we predefine a practical hurdle: at least a 5 percentage-point accuracy margin over the best simple baseline in repeated CV, plus a positive lower bound for the paired accuracy difference on the untouched knockout test. This is a conservative reporting rule, not a universal standard.""")
code("""best_baseline_name = baseline_cv.sort_values("mean_accuracy", ascending=False).iloc[0].method
best_model_pred = temporal_predictions[best_model_name]
best_baseline_pred = temporal_predictions[best_baseline_name]
paired_delta = ((best_model_pred == y_test.to_numpy()).astype(int) -
                (best_baseline_pred == y_test.to_numpy()).astype(int))
paired_boot = paired_delta[bootstrap_indices].mean(axis=1)
cv_margin = best_cv_model_accuracy - best_baseline_cv_accuracy
holdout_delta = paired_delta.mean()
delta_low, delta_high = np.quantile(paired_boot, [.025, .975])
usefulness = "Passes conservative hurdle" if cv_margin >= .05 and delta_low > 0 else "No reliable meaningful gain demonstrated"
practical_verdict = pd.DataFrame([{
    "selected_classifier": best_model_name, "cv_selected_baseline": best_baseline_name,
    "cv_accuracy_margin": cv_margin, "knockout_accuracy_delta": holdout_delta,
    "paired_delta_ci95_low": delta_low, "paired_delta_ci95_high": delta_high,
    "verdict": usefulness,
}])
display(practical_verdict.round(4))
""")
md("""### Takeaway

Only a classifier that clears both the cross-validated margin and the paired knockout uncertainty hurdle earns a tentative practical advantage. Failure to clear it means the data do not establish improvement over simple baselines.""")
md("""## 6. Alternative target: regulation-time result

We reconstruct goals through minute 90 from explicit match-play goal events, crediting own goals to the opposing side and excluding shootout events. Integer minutes prevent exact recovery of `90+` notation, so this is an operational 90-minute target rather than a perfect regulation-time record.""")
code("""events["minute"] = pd.to_numeric(events["minute"], errors="coerce")
event_labels = events.event_type.astype(str).str.lower().str.replace(" ", "_")
reg_events = events[event_labels.str.contains("goal", regex=False) &
                    ~event_labels.str.contains("shootout", regex=False) &
                    events.minute.le(90)].copy()
reg_goal_rows = []
for row in matches.itertuples(index=False):
    h_score = a_score = 0
    current = reg_events[reg_events.match_id.eq(row.match_id)]
    for event in current.itertuples(index=False):
        et = str(event.event_type).lower().replace(" ", "_")
        if event.team_id == row.home_team_id:
            if "own_goal" in et: a_score += 1
            else: h_score += 1
        elif event.team_id == row.away_team_id:
            if "own_goal" in et: h_score += 1
            else: a_score += 1
    label = "H" if h_score > a_score else "A" if a_score > h_score else "D"
    reg_goal_rows.append({"match_id": row.match_id, "reg_home_score": h_score,
                          "reg_away_score": a_score, "regulation_result": label})
regulation = pd.DataFrame(reg_goal_rows).merge(targets, on="match_id", validate="one_to_one")
label_shift = pd.crosstab(regulation.regulation_result, regulation.match_result, margins=True)
display(label_shift)
""")
md("""### Takeaway

Regulation-time and after-extra-time scoreline targets are different estimands because extra-time goals can change the label. Shootout outcomes are excluded from both scoreline targets. The crosstab quantifies label shifts; integer minutes cannot reliably distinguish a 90+ stoppage-time goal.""")
md("""We evaluate logistic regression on the same group-train/knockout-test split for both the regulation-time and after-extra-time scoreline targets. This makes the alternative target directly comparable without changing the feature set.""")
code("""reg_y = regulation.set_index("match_id").loc[X.index, "regulation_result"]
reg_model = make_model("Logistic regression")
reg_model.fit(X.loc[train_ids], reg_y.loc[train_ids])
reg_prob = ordered_probabilities(reg_model, X.loc[test_ids])
reg_pred = reg_model.predict(X.loc[test_ids])
resolved_logistic = fitted_models["Logistic regression"]
resolved_prob = temporal_probabilities["Logistic regression"]
resolved_pred = temporal_predictions["Logistic regression"]
alternative_target_scores = pd.DataFrame([
    {"target": "After extra time (shootout decider remains draw)", "n_knockout_test": len(test_ids),
     "accuracy": accuracy_score(y_test, resolved_pred),
     "log_loss": log_loss(y_test, resolved_prob, labels=CLASS_ORDER),
     "brier": multiclass_brier(y_test, resolved_prob)},
    {"target": "Regulation-time event reconstruction", "n_knockout_test": len(test_ids),
     "accuracy": accuracy_score(reg_y.loc[test_ids], reg_pred),
     "log_loss": log_loss(reg_y.loc[test_ids], reg_prob, labels=CLASS_ORDER),
     "brier": multiclass_brier(reg_y.loc[test_ids], reg_prob)},
])
display(alternative_target_scores.round(4))
""")
md("""### Takeaway

Choose the target that matches the decision: this notebook predicts the scoreline result after extra time, with penalty shootouts labelled as draws; the alternate target predicts the result after 90 minutes. Predicting the tournament winner after shootouts would require a separately defined resolved-winner target. The 32-match test cannot reliably separate small metric differences.""")
md("""## 7. Explainability: permutation importance and SHAP

Permutation importance measures the change in knockout-test log-loss when one feature is shuffled. It uses the group-trained selected model, but with only 32 test fixtures the ranking can be unstable and correlated features can share importance.""")
code("""permutation = permutation_importance(
    best_model, X_test, y_test, scoring="neg_log_loss", n_repeats=30,
    random_state=SEED, n_jobs=-1)
permutation_table = pd.DataFrame({
    "feature": X.columns, "mean_increase_in_log_loss": permutation.importances_mean,
    "sd_increase_in_log_loss": permutation.importances_std,
}).sort_values("mean_increase_in_log_loss", ascending=False)
display(permutation_table.round(4))
""")
md("""### Takeaway

Positive importance means shuffling worsened held-out log-loss; near-zero or negative values mean the feature did not help reliably in this small test. Importance is not a causal effect.""")
md("""SHAP values explain changes in model probabilities relative to a background sample. We use a small, fixed sample of training rows and a small knockout explanation sample to keep computation tractable; this is a global/local diagnostic, not validation of the model. If SHAP is not installed, the cell reports that explicitly and permutation importance remains available.""")
code("""import importlib.util

shap_available = importlib.util.find_spec("shap") is not None
if shap_available:
    import shap

    background = X_train.sample(min(25, len(X_train)), random_state=SEED)
    explain_rows = X_test.head(min(8, len(X_test)))
    explainer = shap.Explainer(best_model.predict_proba, shap.maskers.Independent(background),
                               algorithm="permutation")
    shap_values = explainer(explain_rows, max_evals=2 * X.shape[1] + 1)
    values = np.asarray(shap_values.values)
    if values.ndim == 3:
        mean_abs_shap = np.abs(values).mean(axis=(0, 2))
    else:
        mean_abs_shap = np.abs(values).mean(axis=0)
    shap_summary = pd.DataFrame({"feature": X.columns, "mean_absolute_shap": mean_abs_shap}).sort_values(
        "mean_absolute_shap", ascending=False)
    display(shap_summary.round(5))
else:
    shap_summary = None
    print("SHAP unavailable: install the shap dependency listed in requirements.txt to run this analysis.")
""")
md("""### Takeaway

When available, SHAP values describe this fitted model's local probability changes under the chosen background distribution. With only eight explained fixtures, ranks can change substantially with the sample or background; if unavailable, the explicit message means SHAP was not computed.""")
md("""When SHAP is installed, a horizontal bar chart summarizes mean absolute SHAP values across the explained knockout fixtures and all outcome classes. The missing-dependency branch clearly reports why no chart was created.""")
code("""if shap_available:
    plot_shap = shap_summary.sort_values("mean_absolute_shap")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(plot_shap.feature, plot_shap.mean_absolute_shap, color="#6a4c93")
    label_axes(ax, f"Mean absolute SHAP value: {best_model_name}", "Mean absolute contribution to class probability", "Pre-match feature")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_shap_importance.png", dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)
else:
    print("SHAP figure not created because SHAP is unavailable.")
""")
md("""### Takeaway

Use SHAP when computed and permutation importance to understand model behavior, not to infer that changing a feature would change a match result. Confirm the selected model's baseline margin and holdout uncertainty before using any explanation operationally.""")
md("""## Summary and what's next

This notebook verifies the target, audits and excludes leaky fields, trains three classifiers, compares majority/Elo/market baselines, reports temporal-holdout accuracy/log-loss/Brier and bootstrap intervals, runs repeated stratified CV, checks confusion patterns, evaluates an event-reconstructed regulation target, and uses permutation importance plus SHAP when the dependency is available. Because the knockout test has only 32 matches, small accuracy differences are not trustworthy; no model should be called good unless its baseline margin and probability scores are materially better. Notebook 06 models goals and explores player/team clusters and anomalies.""")

notebook = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = Path(__file__).resolve().parents[1] / "notebooks" / "05_ml_match_outcome.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Wrote {out} with {len(cells)} cells.")
