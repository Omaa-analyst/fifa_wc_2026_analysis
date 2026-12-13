"""Interactive Streamlit dashboard for the FIFA World Cup 2026 analysis."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.data_utils import load_csv

st.set_page_config(page_title="FIFA World Cup 2026 Analysis", page_icon="⚽", layout="wide")

PALETTE = {
    "navy": "#17324D",
    "blue": "#2878B5",
    "teal": "#20A39E",
    "orange": "#F18F01",
    "red": "#D1495B",
    "light": "#DCE6F1",
}
PLOT_TEMPLATE = "plotly_white"
PAGES = [
    "Overview",
    "Groups",
    "Knockout bracket",
    "Teams",
    "Players",
    "Simulation",
    "Models",
    "Data quality",
]
FILES = {
    "matches": "matches.csv",
    "stages": "tournament_stages.csv",
    "teams": "teams.csv",
    "team_stats": "match_team_stats.csv",
    "events": "match_events.csv",
    "players": "player_stats.csv",
    "rosters": "squads_and_players.csv",
    "temporal": "outputs/tables/05_temporal_results.csv",
    "cv": "outputs/tables/05_cv_summary.csv",
    "simulation": "outputs/tables/07_simulation_team_odds.csv",
}


@st.cache_data(show_spinner=False)
def load_dashboard_data():
    loaded, errors = {}, {}
    for key, relative_path in FILES.items():
        try:
            path = (ROOT / relative_path).resolve()
            if key in {"temporal", "cv", "simulation"}:
                if not path.is_file():
                    raise FileNotFoundError(f"Analysis output not found: {path}")
                loaded[key] = pd.read_csv(path)
            else:
                loaded[key] = load_csv(relative_path)
        except Exception as exc:
            errors[key] = f"{relative_path}: {exc}"
    return loaded, errors


DATA, LOAD_ERRORS = load_dashboard_data()


def has_columns(frame, columns, label):
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        st.warning(f"{label} is unavailable because these columns are missing: {', '.join(missing)}.")
        return False
    return True


def require_data(key, columns=None):
    if key not in DATA:
        st.error(f"Could not load {key}: {LOAD_ERRORS.get(key, 'file unavailable')}")
        return None
    frame = DATA[key]
    if columns and not has_columns(frame, columns, key.replace("_", " ").title()):
        return None
    return frame


def labeled_chart(figure, takeaway, height=None):
    figure.update_layout(template=PLOT_TEMPLATE, font=dict(color=PALETTE["navy"]))
    if height is None:
        st.plotly_chart(figure, width="stretch")
    else:
        st.plotly_chart(figure, width="stretch", height=height)
    st.markdown(f"**Takeaway:** {takeaway}")


def make_matches(matches, stages):
    if not has_columns(matches, ["stage_id", "home_score", "away_score"], "Match analysis"):
        return None
    if has_columns(stages, ["stage_id", "stage_name"], "Tournament stages"):
        return matches.merge(stages[["stage_id", "stage_name"]], on="stage_id", how="left", validate="many_to_one")
    return None


def team_names(teams):
    if not has_columns(teams, ["team_id", "team_name"], "Team labels"):
        return {}
    return teams.drop_duplicates("team_id").set_index("team_id")["team_name"].to_dict()


def actual_champion(matches, stages, teams):
    if not has_columns(matches, ["stage_id", "home_team_id", "away_team_id", "home_score", "away_score"], "Final result"):
        return "Unavailable"
    if not has_columns(stages, ["stage_id", "stage_name"], "Tournament stages"):
        return "Unavailable"
    final_ids = stages.loc[stages.stage_name.eq("Final"), "stage_id"]
    final = matches.loc[matches.stage_id.isin(final_ids)]
    if final.empty:
        return "Unavailable"
    row = final.iloc[0]
    if row.home_score > row.away_score:
        winner_id = row.home_team_id
    elif row.away_score > row.home_score:
        winner_id = row.away_team_id
    elif pd.notna(row.get("home_penalty_score")) and pd.notna(row.get("away_penalty_score")):
        winner_id = row.home_team_id if row.home_penalty_score > row.away_penalty_score else row.away_team_id
    else:
        return "Unavailable"
    return team_names(teams).get(winner_id, f"Team {winner_id}")


def score_text(row):
    get_value = row.get if isinstance(row, pd.Series) else lambda key, default=None: getattr(row, key, default)
    home_score_value = get_value("home_score")
    away_score_value = get_value("away_score")
    home_score = int(home_score_value) if pd.notna(home_score_value) else "?"
    away_score = int(away_score_value) if pd.notna(away_score_value) else "?"
    marker = ""
    result_type = str(get_value("result_type", "")).lower()
    if result_type == "aet":
        marker = " (AET)"
    elif result_type == "penalties":
        hp, ap = get_value("home_penalty_score"), get_value("away_penalty_score")
        if pd.notna(hp) and pd.notna(ap):
            marker = f" (pens {int(hp)}-{int(ap)})"
        else:
            marker = " (pens)"
    return f"{home_score}-{away_score}{marker}"


def expand_team_matches(matches):
    required = [
        "match_id", "home_team_id", "away_team_id", "home_score", "away_score",
        "home_xg", "away_xg",
    ]
    if not has_columns(matches, required, "Team match analysis"):
        return None
    home = matches[["match_id", "home_team_id", "home_score", "away_score", "home_xg", "away_xg"]].copy()
    home.columns = ["match_id", "team_id", "goals", "goals_against", "xg_for", "xg_against"]
    away = matches[["match_id", "away_team_id", "away_score", "home_score", "away_xg", "home_xg"]].copy()
    away.columns = ["match_id", "team_id", "goals", "goals_against", "xg_for", "xg_against"]
    return pd.concat([home, away], ignore_index=True)


def page_overview():
    st.title("FIFA World Cup 2026 — Overview")
    matches = require_data("matches", ["home_score", "away_score", "result_type"])
    stages, events, teams = require_data("stages"), require_data("events"), require_data("teams")
    if matches is None:
        return
    joined = make_matches(matches, stages) if stages is not None else None
    if joined is None:
        return

    match_count = len(matches)
    total_goals = (matches.home_score.fillna(0) + matches.away_score.fillna(0)).sum()
    extra_time = matches.result_type.astype(str).str.lower().eq("aet").sum()
    shootouts = matches.result_type.astype(str).str.lower().eq("penalties").sum()
    champions = actual_champion(matches, stages, teams) if teams is not None else "Unavailable"
    metrics = st.columns(6)
    values = [
        ("Matches", f"{match_count:,}"),
        ("Goals", f"{int(total_goals):,}"),
        ("Goals / match", f"{total_goals / match_count:.2f}" if match_count else "—"),
        ("Extra-time games", f"{extra_time:,}"),
        ("Shootouts", f"{shootouts:,}"),
        ("Champion", champions),
    ]
    for column, (label, value) in zip(metrics, values):
        column.metric(label, value)

    stage_goals = joined.assign(
        total_goals=joined.home_score.fillna(0) + joined.away_score.fillna(0)
    ).groupby("stage_name", dropna=False).total_goals.mean().reset_index(name="Goals per match")
    fig = px.bar(stage_goals, x="stage_name", y="Goals per match", color_discrete_sequence=[PALETTE["blue"]])
    fig.update_layout(title="Average goals per match by tournament stage", xaxis_title="Stage", yaxis_title="Goals per match")
    labeled_chart(fig, "This compares match scoreline goals by stage; shootout kicks are not included.")

    result = pd.Series(
        np.select(
            [matches.home_score > matches.away_score, matches.home_score == matches.away_score],
            ["Home win", "Draw"],
            default="Away win",
        ),
        name="Result",
    ).value_counts().rename_axis("Result").reset_index(name="Matches")
    fig = px.bar(
        result, x="Result", y="Matches", color="Result",
        color_discrete_map={"Home win": PALETTE["blue"], "Draw": PALETTE["orange"], "Away win": PALETTE["teal"]},
    )
    fig.update_layout(title="Recorded match result distribution", xaxis_title="Result", yaxis_title="Matches", showlegend=False)
    labeled_chart(fig, "Penalty shootouts resolve advancement but do not change the recorded scoreline draw.")

    if events is None or not has_columns(events, ["event_type", "minute"], "Goal timing"):
        return
    goals = events.loc[events.event_type.isin(["Goal", "Own Goal"])].copy()
    goals["minute"] = pd.to_numeric(goals.minute, errors="coerce")
    goals = goals.loc[goals.minute.between(1, 120)]
    edges = list(range(0, 121, 15))
    labels = [f"{start + 1}-{start + 15}" for start in range(0, 120, 15)]
    goals["15-minute bin"] = pd.cut(goals.minute, bins=edges, labels=labels, include_lowest=True)
    binned = goals["15-minute bin"].value_counts(sort=False).rename_axis("15-minute bin").reset_index(name="Goals")
    fig = px.bar(binned, x="15-minute bin", y="Goals", color_discrete_sequence=[PALETTE["teal"]])
    fig.update_layout(title="Goals by 15-minute interval", xaxis_title="Match minute", yaxis_title="Goals")
    labeled_chart(fig, "This uses goal and own-goal events; shootout kicks are excluded.")


def compute_group_standings(group, matches, teams, stages):
    required = ["team_id", "team_name", "group_letter"]
    if not has_columns(teams, required, "Group standings"):
        return None, None
    group_teams = teams.loc[teams.group_letter.astype(str).eq(str(group)), required].copy()
    team_ids = set(group_teams.team_id)
    all_matches = make_matches(matches, stages)
    if all_matches is None:
        return None, None
    games = all_matches.loc[
        all_matches.stage_name.eq("Group Stage")
        & all_matches.home_team_id.isin(team_ids)
        & all_matches.away_team_id.isin(team_ids)
    ].copy()
    table = {team_id: {"P": 0, "W": 0, "D": 0, "L": 0, "GF": 0, "GA": 0, "Pts": 0} for team_id in team_ids}
    for row in games.itertuples():
        if pd.isna(row.home_score) or pd.isna(row.away_score):
            continue
        home, away = table[row.home_team_id], table[row.away_team_id]
        hs, aws = int(row.home_score), int(row.away_score)
        home["P"] += 1
        away["P"] += 1
        home["GF"] += hs
        home["GA"] += aws
        away["GF"] += aws
        away["GA"] += hs
        if hs > aws:
            home["W"] += 1
            home["Pts"] += 3
            away["L"] += 1
        elif hs < aws:
            away["W"] += 1
            away["Pts"] += 3
            home["L"] += 1
        else:
            home["D"] += 1
            away["D"] += 1
            home["Pts"] += 1
            away["Pts"] += 1
    standings = pd.DataFrame(
        [{"team_id": team_id, **stats} for team_id, stats in table.items()]
    ).merge(group_teams, on="team_id", validate="one_to_one")
    standings["GD"] = standings.GF - standings.GA
    standings = standings.sort_values(["Pts", "GD", "GF", "team_name"], ascending=[False, False, False, True]).reset_index(drop=True)
    standings.insert(0, "Position", np.arange(1, len(standings) + 1))
    return standings, games


def actual_third_place_qualifiers(matches, stages, teams):
    if not has_columns(matches, ["stage_id", "home_team_id", "away_team_id"], "Knockout qualifiers"):
        return set()
    r32_ids = stages.loc[stages.stage_name.eq("Round of 32"), "stage_id"]
    r32 = matches.loc[matches.stage_id.isin(r32_ids)]
    participants = set(r32.home_team_id.dropna()) | set(r32.away_team_id.dropna())
    third_ids = set()
    for group in teams.group_letter.dropna().unique():
        standing, _ = compute_group_standings(group, matches, teams, stages)
        if standing is not None and len(standing) >= 3:
            third_ids.add(standing.iloc[2].team_id)
    return participants & third_ids


def page_groups():
    st.title("Groups")
    matches = require_data("matches", ["match_id", "stage_id", "home_team_id", "away_team_id", "home_score", "away_score"])
    teams, stages = require_data("teams"), require_data("stages")
    if matches is None or teams is None or stages is None:
        return
    if not has_columns(teams, ["group_letter"], "Group selector"):
        return
    groups = sorted(teams.group_letter.dropna().astype(str).unique())
    selected = st.selectbox("Select a group", groups)
    standings, games = compute_group_standings(selected, matches, teams, stages)
    if standings is None:
        return
    st.subheader(f"Group {selected} standings")
    st.dataframe(standings[["Position", "team_name", "P", "W", "D", "L", "GF", "GA", "GD", "Pts"]], hide_index=True, width="stretch")
    st.markdown("**Takeaway:** Standings are computed from group-stage scores using 3 points for a win and 1 for a draw.")

    names = team_names(teams)
    ids = list(standings.team_id)
    matrix = np.full((len(ids), len(ids)), np.nan)
    labels = np.full((len(ids), len(ids)), "", dtype=object)
    for row in games.itertuples():
        home_i, away_i = ids.index(row.home_team_id), ids.index(row.away_team_id)
        if pd.notna(row.home_score) and pd.notna(row.away_score):
            matrix[home_i, away_i] = row.home_score - row.away_score
            labels[home_i, away_i] = f"{int(row.home_score)}-{int(row.away_score)}"
    fig = go.Figure(go.Heatmap(
        z=matrix, x=[names.get(i, str(i)) for i in ids], y=[names.get(i, str(i)) for i in ids],
        text=labels, texttemplate="%{text}", colorscale="RdBu", zmid=0, colorbar_title="Goal margin",
    ))
    fig.update_layout(title=f"Group {selected} match score heatmap", xaxis_title="Away team", yaxis_title="Home team")
    labeled_chart(fig, "Each filled cell shows the actual score for the row team's home match; blank cells are not fixtures.")

    all_rows = []
    for group in groups:
        table, _ = compute_group_standings(group, matches, teams, stages)
        if table is not None and len(table) >= 3:
            all_rows.append(table.iloc[2][["Position", "team_id", "team_name", "Pts", "GD", "GF"]].to_dict())
    third_race = pd.DataFrame(all_rows)
    qualifiers = actual_third_place_qualifiers(matches, stages, teams)
    if third_race.empty:
        st.warning("Could not compute the third-place standings from available group data.")
        return
    third_race["Qualified for Round of 32"] = third_race.team_id.isin(qualifiers)
    third_race = third_race.rename(columns={"Position": "Group position"})
    third_race = third_race.sort_values(["Pts", "GD", "GF"], ascending=False)
    st.subheader("Third-place race")
    st.dataframe(
        third_race[["team_name", "Pts", "GD", "GF", "Qualified for Round of 32"]],
        hide_index=True, width="stretch",
    )
    st.markdown("**Takeaway:** Highlighted teams are the third-place finishers actually found in the Round-of-32 fixtures.")


def knockout_frame(matches, stages):
    joined = make_matches(matches, stages)
    if joined is None:
        return None
    stages_order = ["Round of 32", "Round of 16", "Quarter-finals", "Semi-finals", "Final"]
    return joined.loc[joined.stage_name.isin(stages_order)].copy(), stages_order


def page_knockout():
    st.title("Knockout bracket")
    matches = require_data("matches", ["match_id", "stage_id", "home_team_id", "away_team_id", "home_score", "away_score"])
    stages, teams = require_data("stages"), require_data("teams")
    if matches is None or stages is None or teams is None:
        return
    result = knockout_frame(matches, stages)
    if result is None:
        return
    games, order = result
    names = team_names(teams)
    st.caption("Scores show regulation plus extra time; shootout scores are shown separately in parentheses.")
    columns = st.columns(len(order))
    for column, stage in zip(columns, order):
        with column:
            st.markdown(f"**{stage}**")
            stage_games = games.loc[games.stage_name.eq(stage)].sort_values("match_id")
            if stage_games.empty:
                st.caption("No match data")
                continue
            for row in stage_games.itertuples():
                home = names.get(row.home_team_id, f"Team {row.home_team_id}")
                away = names.get(row.away_team_id, f"Team {row.away_team_id}")
                with st.container(border=True):
                    st.caption(f"Match {row.match_id}")
                    st.markdown(f"**{home}**")
                    st.markdown(f"{score_text(row)}")
                    st.markdown(f"**{away}**")
    st.markdown("**Takeaway:** Advancement scores are kept separate from penalty shootout scores.")

    options = teams[["team_id", "team_name"]].drop_duplicates().sort_values("team_name")
    selected_id = st.selectbox(
        "Show a team's tournament path",
        options.team_id.tolist(),
        format_func=lambda value: f"{names.get(value, value)} (ID {value})",
    )
    path = games.loc[(games.home_team_id == selected_id) | (games.away_team_id == selected_id)].copy()
    path["Opponent"] = path.apply(
        lambda row: names.get(row.away_team_id if row.home_team_id == selected_id else row.home_team_id, "Unknown"), axis=1
    )
    path["Score"] = path.apply(score_text, axis=1)
    path = path[["stage_name", "Opponent", "Score"]].rename(columns={"stage_name": "Stage"})
    st.dataframe(path, hide_index=True, width="stretch")
    st.markdown("**Takeaway:** The path is filtered by the selected team ID, so repeated or truncated player/team names are not used as join keys.")


def team_per_match(matches, team_stats):
    expanded = expand_team_matches(matches)
    needed = ["match_id", "team_id", "possession_pct", "total_shots", "corners", "fouls", "yellow_cards", "second_yellow_cards", "red_cards"]
    if expanded is None or not has_columns(team_stats, needed, "Team statistics"):
        return None
    stats = team_stats[needed].copy()
    merged = expanded.merge(stats, on=["match_id", "team_id"], how="left", validate="one_to_one")
    merged["cards"] = merged[["yellow_cards", "second_yellow_cards", "red_cards"]].sum(axis=1, min_count=1)
    return merged


def page_teams():
    st.title("Teams")
    st.caption("Team statistics include possession discrepancies noted in the audit; interpret possession comparisons cautiously.")
    matches = require_data("matches")
    team_stats, teams = require_data("team_stats"), require_data("teams")
    if matches is None or team_stats is None or teams is None:
        return
    per_match = team_per_match(matches, team_stats)
    if per_match is None:
        return
    names = team_names(teams)
    summary = per_match.groupby("team_id").agg(
        xG_for=("xg_for", "mean"), xG_against=("xg_against", "mean"),
        shots=("total_shots", "mean"), possession=("possession_pct", "mean"),
        corners=("corners", "mean"), fouls=("fouls", "mean"), cards=("cards", "mean"),
    ).reset_index()
    summary["team_name"] = summary.team_id.map(names)
    summary = summary.dropna(subset=["team_name"])
    if summary.empty:
        st.warning("No team summary rows are available.")
        return
    choices = summary.sort_values("team_name")
    selected = st.multiselect("Choose two teams to compare", choices.team_name.tolist(), default=choices.team_name.head(min(2, len(choices))).tolist(), max_selections=2)
    if len(selected) != 2:
        st.info("Select exactly two teams to display the radar comparison.")
    else:
        selected_rows = summary.loc[summary.team_name.isin(selected)].copy()
        dimensions = ["xG_for", "xG_against", "shots", "possession", "corners", "fouls", "cards"]
        # Percentile ranks make metrics with different units comparable on one radar.
        percentiles = summary[dimensions].rank(pct=True)
        percentiles["team_id"] = summary.team_id.to_numpy()
        radar = selected_rows[["team_id", "team_name"]].merge(percentiles, on="team_id", validate="one_to_one")
        labels = ["xG for", "xG against", "Shots", "Possession", "Corners", "Fouls", "Cards"]
        fig = go.Figure()
        for row in radar.itertuples():
            values = [getattr(row, column) for column in dimensions]
            fig.add_trace(go.Scatterpolar(r=values + [values[0]], theta=labels + [labels[0]], fill="toself", name=row.team_name))
        fig.update_layout(title="Team comparison (percentile of per-match averages)", polar=dict(radialaxis=dict(visible=True, range=[0, 1], title="Team percentile")), showlegend=True)
        labeled_chart(fig, "Each axis ranks a team's average match profile against all teams; possession is affected by audited source inconsistencies.")

    scatter = per_match[["xg_for", "goals"]].apply(pd.to_numeric, errors="coerce").dropna()
    if scatter.empty:
        st.warning("xG vs goals is unavailable because no numeric rows remain.")
        return
    correlation = scatter.xg_for.corr(scatter.goals)
    fig = px.scatter(scatter, x="xg_for", y="goals", opacity=0.65, color_discrete_sequence=[PALETTE["blue"]])
    if len(scatter) > 1 and scatter.xg_for.nunique() > 1:
        slope, intercept = np.polyfit(scatter.xg_for, scatter.goals, 1)
        x_values = np.linspace(scatter.xg_for.min(), scatter.xg_for.max(), 100)
        fig.add_trace(go.Scatter(x=x_values, y=slope * x_values + intercept, mode="lines", name="Linear trend", line=dict(color=PALETTE["red"])))
    fig.update_layout(
        title=f"Team-match xG vs goals (Pearson r = {correlation:.3f})",
        xaxis_title="Expected goals (xG)", yaxis_title="Goals scored",
    )
    labeled_chart(fig, f"Across {len(scatter)} team-match rows, observed goals and xG have Pearson correlation r={correlation:.3f}.")


def page_players():
    st.title("Players")
    players = require_data("players", ["player_id", "player_name", "team_id", "position", "minutes_played", "goals", "assists"])
    teams = require_data("teams")
    if players is None or teams is None:
        return
    team_stats = teams[["team_id", "team_name"]].drop_duplicates("team_id")
    data = players.merge(team_stats, on="team_id", how="left", validate="many_to_one")
    data["minutes_played"] = pd.to_numeric(data.minutes_played, errors="coerce").fillna(0)
    for column in ["goals", "assists"]:
        data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0)
    max_minutes = int(data.minutes_played.max()) if not data.empty else 0
    threshold = st.slider("Minimum minutes played", min_value=0, max_value=max(max_minutes, 1), value=min(90, max_minutes), step=30)
    eligible = data.loc[data.minutes_played >= threshold].copy()
    eligible["G+A per 90"] = np.where(
        eligible.minutes_played > 0,
        (eligible.goals + eligible.assists) * 90 / eligible.minutes_played,
        np.nan,
    )
    left, right = st.columns(2)
    with left:
        st.subheader("Top scorers")
        st.dataframe(
            eligible.sort_values(["goals", "minutes_played"], ascending=[False, True])[["player_name", "team_name", "goals", "minutes_played"]].head(10),
            hide_index=True, width="stretch",
        )
        st.markdown("**Takeaway:** Goals are ordered from the recorded player-stat table after the minimum-minutes filter.")
    with right:
        st.subheader("Top assisters")
        st.dataframe(
            eligible.sort_values(["assists", "minutes_played"], ascending=[False, True])[["player_name", "team_name", "assists", "minutes_played"]].head(10),
            hide_index=True, width="stretch",
        )
        st.markdown("**Takeaway:** Assists are ordered from the same filtered player-stat table.")

    st.subheader("Goals plus assists per 90")
    positions = ["All"] + sorted(eligible.position.dropna().astype(str).unique().tolist())
    teams_filter = ["All"] + sorted(eligible.team_name.dropna().astype(str).unique().tolist())
    filters = st.columns(2)
    position_filter = filters[0].selectbox("Position", positions)
    team_filter = filters[1].selectbox("Team", teams_filter)
    filtered = eligible.copy()
    if position_filter != "All":
        filtered = filtered.loc[filtered.position.astype(str).eq(position_filter)]
    if team_filter != "All":
        filtered = filtered.loc[filtered.team_name.eq(team_filter)]
    rate_table = filtered.sort_values("G+A per 90", ascending=False)[["player_id", "player_name", "team_name", "position", "minutes_played", "goals", "assists", "G+A per 90"]].head(25)
    st.dataframe(rate_table, hide_index=True, width="stretch")
    st.markdown("**Takeaway:** Per-90 rates are shown only for players meeting the selected minimum-minutes threshold.")

    st.subheader("Player profile")
    if data.empty:
        st.warning("No player rows are available.")
        return
    profile_ids = data.player_id.dropna().drop_duplicates().tolist()
    selected_id = st.selectbox(
        "Select player",
        profile_ids,
        format_func=lambda value: f"{data.loc[data.player_id.eq(value), 'player_name'].iloc[0]} (ID {value})",
    )
    profile = data.loc[data.player_id.eq(selected_id)].iloc[0]
    st.write({
        "Player": profile.player_name,
        "Team": profile.team_name,
        "Position": profile.position,
        "Minutes": int(profile.minutes_played),
        "Goals": int(profile.goals),
        "Assists": int(profile.assists),
        "Goals + assists per 90": round((profile.goals + profile.assists) * 90 / profile.minutes_played, 3) if profile.minutes_played > 0 else None,
    })
    st.markdown("**Takeaway:** Player profiles and team labels are associated through player_id and team_id, never player-name joins.")
    st.caption("Player shots, shots on target, and average-rating fields are empty in the source data, so I do not chart them.")


def page_simulation():
    st.title("Tournament simulation")
    st.caption("These are the saved results from notebook 07's 10,000 seeded simulations; they are illustrative, not calibrated forecasts.")
    odds = require_data("simulation", ["team_id", "team_name", "Round of 32", "Round of 16", "Quarter-finals", "Semi-finals", "Final", "Title", "title_rank"])
    if odds is None:
        return
    odds = odds.sort_values("Title", ascending=False)
    fig = px.bar(
        odds.sort_values("Title"), x="Title", y="team_name", orientation="h",
        color_discrete_sequence=[PALETTE["blue"]],
    )
    fig.update_layout(title="Pre-tournament Elo simulation: title odds by team", xaxis_title="Probability of winning the title", yaxis_title="Team", xaxis_tickformat=".0%")
    labeled_chart(fig, f"Title odds sum to {odds.Title.sum():.3f}; the simulation uses only pre-tournament Elo and group assignments.")

    stages = ["Round of 32", "Round of 16", "Quarter-finals", "Semi-finals", "Final", "Title"]
    z = odds[stages].to_numpy(dtype=float)
    fig = go.Figure(go.Heatmap(z=z, x=stages, y=odds.team_name, colorscale="Blues", colorbar=dict(title="Reach probability", tickformat=".0%"), hovertemplate="%{y}<br>%{x}: %{z:.1%}<extra></extra>"))
    fig.update_layout(title="Probability of reaching each tournament stage", xaxis_title="Stage reached", yaxis_title="Team")
    labeled_chart(fig, "Stage probabilities are conditional on the notebook's Elo, draw-rate, scoreline, and simplified bracket assumptions.")
    st.subheader("Team odds")
    st.dataframe(odds[["title_rank", "team_name"] + stages], hide_index=True, width="stretch")
    st.markdown("**Takeaway:** Title odds sum to one up to Monte Carlo rounding; individual stage-reach probabilities should decline down the tournament.")
    st.info("Notebook 07 assumes a 24% draw rate, simulated group scorelines and tie-breaks, fair 50/50 advancement after a knockout draw, and Elo-seeded Round-of-32 slots because official third-place slotting is absent.")


def page_models():
    st.title("Models")
    st.warning("The temporal knockout holdout has only 32 matches, so small metric differences cannot reliably rank models.")
    temporal = require_data("temporal", ["method", "accuracy"])
    cv = require_data("cv", ["method", "mean_accuracy"])
    if temporal is not None:
        temporal_display = temporal.copy()
        if "log_loss" in temporal_display.columns:
            temporal_display["log_loss"] = pd.to_numeric(temporal_display.log_loss, errors="coerce")
        st.subheader("Group-stage trained, knockout-tested")
        st.dataframe(temporal_display, hide_index=True, width="stretch")
        st.markdown("**Takeaway:** This temporal split tests transfer from group matches to a 32-match knockout holdout.")
    if temporal is not None and cv is not None:
        combined = pd.concat([
            temporal[["method", "accuracy"]].assign(evaluation="Knockout holdout").rename(columns={"accuracy": "Accuracy"}),
            cv[["method", "mean_accuracy"]].rename(columns={"mean_accuracy": "Accuracy"}).assign(evaluation="Repeated CV"),
        ], ignore_index=True)
        fig = px.bar(combined, x="method", y="Accuracy", color="evaluation", barmode="group", color_discrete_sequence=[PALETTE["blue"], PALETTE["orange"]])
        fig.update_layout(title="Baseline and classifier accuracy by evaluation", xaxis_title="Method", yaxis_title="Accuracy", yaxis_tickformat=".0%")
        labeled_chart(fig, "The notebook reports descriptive accuracy for two different validation designs; they are not interchangeable.")
    if cv is not None:
        st.subheader("Repeated stratified cross-validation")
        st.dataframe(cv, hide_index=True, width="stretch")
        st.markdown("**Takeaway:** The model table includes the notebook's repeated-CV summary, and should be interpreted alongside the small temporal holdout.")


def page_data_quality():
    st.title("Data quality")
    audit = pd.DataFrame([
        {
            "Issue": "Possession totals",
            "Evidence": "24 matches have combined possession outside 99–101%; some totals are as low as 81%.",
            "Impact": "Possession-based team comparisons may reflect source inconsistencies.",
        },
        {
            "Issue": "Empty player shot fields",
            "Evidence": "Player shots, shots on target, and average rating are entirely empty.",
            "Impact": "These fields are excluded rather than interpreted as zero.",
        },
        {
            "Issue": "Estimated market values",
            "Evidence": "61 market values exceeded a 3×IQR outlier screen.",
            "Impact": "Values and units are estimates; outlier flags do not prove errors.",
        },
        {
            "Issue": "Player names",
            "Evidence": "Seven names are short or potentially truncated; two name strings repeat across distinct IDs.",
            "Impact": "I use stable IDs for joins and do not infer identity from names.",
        },
        {
            "Issue": "Small match sample",
            "Evidence": "The tournament dataset contains 104 matches.",
            "Impact": "Statistical tests and model comparisons are exploratory, especially the 32-match knockout test.",
        },
    ])
    st.dataframe(audit, hide_index=True, width="stretch")
    st.markdown("**Takeaway:** These audit issues constrain interpretation; the dashboard preserves missingness and avoids treating empty fields as observed zeros.")


def render_sidebar():
    with st.sidebar:
        st.title("FIFA World Cup 2026")
        st.markdown("[Project repository](https://github.com/Omaa-analyst/fifa_wc_2026_analysis)")
        st.caption("Dataset: Islam, MD Mominul (2026), Research Square preprint, DOI 10.21203/rs.3.rs-10487060/v1.")
        return st.radio("Navigate", PAGES, label_visibility="collapsed")


page = render_sidebar()
if page == "Overview":
    page_overview()
elif page == "Groups":
    page_groups()
elif page == "Knockout bracket":
    page_knockout()
elif page == "Teams":
    page_teams()
elif page == "Players":
    page_players()
elif page == "Simulation":
    page_simulation()
elif page == "Models":
    page_models()
elif page == "Data quality":
    page_data_quality()
