# %% Imports

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from html import escape

from prediction import load_models
from visualization import draw_football_field

from explainability import (
    explain_prediction,
    plot_feature_contributions
)
from team_badges import team_badge


# %% Load Data

from config import (
    REPLAY_DATA_PATH,
    TEAM_DATA_PATH
)


@st.cache_data
def load_replay_data():

    return pd.read_parquet(
        REPLAY_DATA_PATH
    )


@st.cache_data
def load_team_data():

    return pd.read_csv(
        TEAM_DATA_PATH
    )

# %% Team Information

def get_team_info(team):

    team_data = load_team_data()

    selection = team_data[
        team_data["team_abbr"] == team
    ]

    if selection.empty:

        return {
            "team_name": team,
            "team_color": "#243952",
            "team_color2": "#FFFFFF"
        }

    return selection.iloc[0].to_dict()


# %% Calculate Game Predictions

@st.cache_data
def calculate_game_predictions(game_data):

    rf_bundle, xgb_bundle = load_models()

    features = rf_bundle[
        "preprocessor"
    ].feature_names_in_

    X = game_data[list(features)].copy()

    # Random Forest

    rf_X = rf_bundle["preprocessor"].transform(X)

    rf_X = rf_X[:, rf_bundle["feature_mask"]]

    pass_index = list(
        rf_bundle["model"].classes_
    ).index("pass")

    rf_probs = rf_bundle["model"].predict_proba(
        rf_X
    )[:, pass_index]

    # XGBoost

    xgb_X = xgb_bundle["preprocessor"].transform(X)

    xgb_X = xgb_X[:, xgb_bundle["feature_mask"]]

    if hasattr(xgb_X, "toarray"):
        xgb_X = xgb_X.toarray()

    xgb_X = xgb_X.astype(np.float32)

    xgb_probs = xgb_bundle["model"].predict_proba(
        xgb_X
    )[:, 1]

    # Ensemble

    return (rf_probs + xgb_probs) / 2


# %% Game Clock

def get_game_clock(play):

    quarter = int(play["qtr"])

    if quarter > 4:
        return "—"

    quarter_seconds = int(
        play["game_seconds_remaining"]
        - (4 - quarter) * 900
    )

    quarter_seconds = max(
        0, min(900, quarter_seconds)
    )

    minutes, seconds = divmod(
        quarter_seconds, 60
    )

    return f"{minutes:02d}:{seconds:02d}"


# %% Play Navigation

def move_play(key, step, max_plays):

    st.session_state[key] = max(
        1,
        min(
            max_plays,
            st.session_state[key] + step
        )
    )


# %% Compact Scoreboard

def render_scoreboard(play):

    away_team = play["away_team"]
    home_team = play["home_team"]

    away_score = int(play["total_away_score"])
    home_score = int(play["total_home_score"])

    away_info = get_team_info(away_team)
    home_info = get_team_info(home_team)

    away_ball = (
        "🏈" if play["posteam"] == away_team else ""
    )

    home_ball = (
        "🏈" if play["posteam"] == home_team else ""
    )

    away_image = team_badge(
        away_team,
        away_info,
        size=65
    )

    home_image = team_badge(
        home_team,
        home_info,
        size=65
    )

    down_names = {
        1: "1st",
        2: "2nd",
        3: "3rd",
        4: "4th"
    }

    distance = (
        "Goal" if play["goal_to_go"]
        else str(int(play["ydstogo"]))
    )

    down_text = (
        f'{down_names[int(play["down"])]} & {distance}'
    )

    clock = get_game_clock(play)

    quarter = (
        f'Q{int(play["qtr"])}'
        if play["qtr"] <= 4 else "OT"
    )

    st.html(f"""
<style>

.scorebug {{
    background: #101720;
    border-radius: 12px;
    overflow: hidden;
    color: #ffffff;
    margin: 15px auto 20px auto;
    max-width: 820px;
    border: 1px solid #303d4d;
    font-family: Arial, sans-serif;
}}

.scorebug-main {{
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    align-items: stretch;
}}

.scorebug-team {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 18px;
    gap: 12px;
    background: #202b38;
}}

.scorebug-team .team-badge {{
    width: 36px !important;
    height: 36px !important;
    font-size: 12px !important;
}}

.scorebug-name {{
    font-size: 23px;
    font-weight: 700;
    white-space: nowrap;
}}

.scorebug-role {{
    font-size: 11px;
    color: #a0aec0;
    letter-spacing: 1px;
}}

.scorebug-score {{
    font-size: 40px;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
}}

.scorebug-clock {{
    padding: 12px 24px;
    min-width: 120px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    background: #0a1018;
}}

.scorebug-quarter {{
    font-size: 15px;
    color: #a0aec0;
}}

.scorebug-time {{
    font-size: 28px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
}}

.scorebug-possession {{
    display: inline-block;
    width: 25px;
    font-size: 18px;
    text-align: center;
}}

.scorebug-down {{
    padding: 10px;
    background: #151f2c;
    text-align: center;
    font-size: 20px;
    font-weight: 700;
    border-top: 1px solid #303d4d;
}}

@media (max-width: 650px) {{

    .scorebug-team {{
        padding: 8px;
        gap: 5px;
    }}

    .scorebug-team .team-badge {{
    width: 36px !important;
    height: 36px !important;
    font-size: 12px !important;
}}

    .scorebug-score {{
        font-size: 25px;
    }}

    .scorebug-name {{
        font-size: 15px;
    }}

    .scorebug-clock {{
        padding: 8px;
        min-width: 65px;
    }}

    .scorebug-time {{
        font-size: 19px;
    }}
}}

</style>

<div class="scorebug">

    <div class="scorebug-main">

        <div class="scorebug-team">

            {away_image}

            <div>
                <div class="scorebug-role">AWAY</div>

                <div class="scorebug-name">
                    {escape(str(away_team))}

                    <span class="scorebug-possession">
                        {away_ball}
                    </span>
                </div>
            </div>

            <div class="scorebug-score">
                {away_score}
            </div>

        </div>

        <div class="scorebug-clock">

            <div class="scorebug-quarter">
                {quarter}
            </div>

            <div class="scorebug-time">
                {clock}
            </div>

        </div>

        <div class="scorebug-team">

            <div class="scorebug-score">
                {home_score}
            </div>

            <div>
                <div class="scorebug-role">HOME</div>

                <div class="scorebug-name">

                    <span class="scorebug-possession">
                        {home_ball}
                    </span>

                    {escape(str(home_team))}
                </div>
            </div>

            {home_image}

        </div>

    </div>

    <div class="scorebug-down">
        {down_text}
    </div>

</div>
""")


# %% Replay Dashboard

def render_replay():

    st.title("Historical Game Replay")

    replay_df = load_replay_data()

    # Game selection

    weeks = sorted(
        replay_df["week"].unique()
    )

    selected_week = st.sidebar.selectbox(
        "NFL Week",
        weeks
    )

    week_data = replay_df[
        replay_df["week"] == selected_week
    ]

    games = sorted(
        week_data["game_id"].unique()
    )

    selected_game = st.sidebar.selectbox(
        "Select Game",
        games
    )

    game_data = week_data[
        week_data["game_id"] == selected_game
    ].sort_values(
        "play_id"
    ).reset_index(drop=True)

    # Game predictions

    game_probs = calculate_game_predictions(
        game_data
    )

    game_predictions = np.where(
        game_probs >= 0.5,
        "pass",
        "run"
    )

    game_correct = (
        game_predictions
        == game_data["actual_play"].to_numpy()
    )

    # Play navigation

    st.subheader(selected_game)

    play_key = f"replay_{selected_game}"

    if play_key not in st.session_state:
        st.session_state[play_key] = 1

    col1, col2, col3 = st.columns([1, 3, 1])

    with col1:

        st.button(
            "◀ Previous",
            on_click=move_play,
            args=(play_key, -1, len(game_data)),
            disabled=(
                st.session_state[play_key] == 1
            )
        )

    with col2:

        st.write(
            f"Play {st.session_state[play_key]} "
            f"of {len(game_data)}"
        )

    with col3:

        st.button(
            "Next ▶",
            on_click=move_play,
            args=(play_key, 1, len(game_data)),
            disabled=(
                st.session_state[play_key]
                == len(game_data)
            )
        )

    if len(game_data) > 1:

        play_index = st.slider(
            "Select Play",
            min_value=1,
            max_value=len(game_data),
            key=play_key
        ) - 1

    else:

        play_index = 0

    play = game_data.iloc[play_index]

    st.progress(
        (play_index + 1) / len(game_data)
    )

    # Compact scoreboard

    render_scoreboard(play)

    # Football field

    offense_info = get_team_info(
        play["posteam"]
    )

    defense_info = get_team_info(
        play["defteam"]
    )

    fig = draw_football_field(
        play["yardline_100"],
        play["ydstogo"],
        play["posteam"],
        play["defteam"],
        offense_color=offense_info.get(
            "team_color", "#243952"
        ),
        defense_color=defense_info.get(
            "team_color", "#243952"
        )
    )

    with st.container(horizontal_alignment="center"):
        st.pyplot(fig, width=820)

    plt.close(fig)

    # Model Prediction

    pass_probability = float(
        game_probs[play_index]
    )

    run_probability = 1 - pass_probability

    prediction = game_predictions[play_index]

    st.subheader("Model Prediction")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Predicted Play",
        prediction.upper()
    )

    col2.metric(
        "Pass Probability",
        f"{pass_probability:.1%}"
    )

    col3.metric(
        "Run Probability",
        f"{run_probability:.1%}"
    )

    st.write("Pass Probability")
    st.progress(pass_probability)

    st.write("Run Probability")
    st.progress(run_probability)

    # Reveal actual play

    reveal = st.checkbox(
        "Reveal Actual Play",
        key=f"reveal_{selected_game}_{play_index}"
    )

    if reveal:

        actual = play["actual_play"]

        st.subheader(
            f"Actual Play: {actual.upper()}"
        )

        if prediction == actual:

            st.success("Correct Prediction")

        else:

            st.error("Incorrect Prediction")

        st.write(play["desc"])

    # Cumulative game performance

    evaluated_plays = play_index + int(reveal)

    correct_plays = int(
        game_correct[:evaluated_plays].sum()
    )

    incorrect_plays = (
        evaluated_plays - correct_plays
    )

    st.divider()

    st.subheader("Game Performance")

    col1, col2, col3 = st.columns(3)

    if evaluated_plays > 0:

        cumulative_accuracy = (
            correct_plays / evaluated_plays
        )

        col1.metric(
            "Cumulative Accuracy",
            f"{cumulative_accuracy:.1%}"
        )

    else:

        col1.metric(
            "Cumulative Accuracy",
            "—"
        )

    col2.metric(
        "Correct Predictions",
        correct_plays
    )

    col3.metric(
        "Incorrect Predictions",
        incorrect_plays
    )

    st.caption(
        f"{evaluated_plays} plays evaluated."
    )

    # SHAP explanation

    st.divider()

    if st.checkbox(
        "Show Model Explanation",
        value=True
    ):

        _, xgb_bundle = load_models()

        features = xgb_bundle[
            "preprocessor"
        ].feature_names_in_

        model_input = play[list(features)]

        explanation = explain_prediction(
            model_input
        )

        fig = plot_feature_contributions(
            explanation
        )

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "SHAP explanation of the XGBoost component."
        )