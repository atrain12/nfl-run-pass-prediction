# %% Imports

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from prediction import predict_run_pass
from replay import render_replay
from performance import render_performance
from config import (
    TEAM_DATA_PATH,
    HISTORICAL_STATS_PATH
)
from team_badges import team_badge

# %% Page Configuration

st.set_page_config(
    page_title="NFL Run/Pass Predictor",
    page_icon="🏈",
    layout="wide"
)


# %% Dashboard Navigation

page = st.sidebar.radio(
    "Navigation",
    [
        "Play Predictor",
        "Historical Game Replay",
        "Model Performance"
    ]
)

st.sidebar.divider()


if page == "Historical Game Replay":

    render_replay()
    st.stop()


if page == "Model Performance":

    render_performance()
    st.stop()


# %% Play Predictor Header

st.title("NFL Run/Pass Predictor")

st.caption(
    "Machine Learning based NFL Playcalling Prediction"
)

prediction_panel = st.container()


# %% NFL Teams

teams = [
    "ARI", "ATL", "BAL", "BUF",
    "CAR", "CHI", "CIN", "CLE",
    "DAL", "DEN", "DET", "GB",
    "HOU", "IND", "JAX", "KC",
    "LA", "LAC", "LV", "MIA",
    "MIN", "NE", "NO", "NYG",
    "NYJ", "PHI", "PIT", "SEA",
    "SF", "TB", "TEN", "WAS"
]

# %% Game Situation

st.sidebar.header("Game Situation")

# Initialize selected teams

if "selected_offense" not in st.session_state:
    st.session_state.selected_offense = "KC"

if "selected_defense" not in st.session_state:
    st.session_state.selected_defense = "BUF"


# Prevent identical teams

def update_offense():

    if (
        st.session_state.selected_offense
        == st.session_state.selected_defense
    ):

        st.session_state.selected_defense = next(
            team for team in teams
            if team != st.session_state.selected_offense
        )


def update_defense():

    if (
        st.session_state.selected_offense
        == st.session_state.selected_defense
    ):

        st.session_state.selected_offense = next(
            team for team in teams
            if team != st.session_state.selected_defense
        )


# Team selection

posteam = st.sidebar.selectbox(
    "Offensive Team",
    teams,
    key="selected_offense",
    on_change=update_offense
)

defteam = st.sidebar.selectbox(
    "Defensive Team",
    teams,
    key="selected_defense",
    on_change=update_defense
)

posteam_type = st.sidebar.radio(
    "Offense Location",
    ["home", "away"]
)

down = st.sidebar.selectbox(
    "Down",
    [1, 2, 3, 4],
    index=2
)
# Initialize session state

if "yardline_input" not in st.session_state:
    st.session_state.yardline_input = 45

if "distance_input" not in st.session_state:
    st.session_state.distance_input = 8


yardline_100 = st.sidebar.slider(
    "Yards to Opponent End Zone",
    min_value=1,
    max_value=99,
    key="yardline_input"
)

# Prevent yards to go exceeding distance to end zone
st.session_state.distance_input = min(
    st.session_state.distance_input,
    yardline_100
)

ydstogo = st.sidebar.number_input(
    "Yards to Go",
    min_value=1,
    max_value=99,
    key="distance_input"
)

qtr = st.sidebar.selectbox(
    "Quarter",
    [1, 2, 3, 4],
    index=3
)

minutes = st.sidebar.slider(
    "Minutes Remaining in Quarter",
    0, 15, 5
)

seconds = st.sidebar.slider(
    "Seconds",
    0, 59 if minutes < 15 else 0,
    0
) if minutes < 15 else 0

quarter_seconds_remaining = minutes * 60 + seconds

game_seconds_remaining = (
    (4 - qtr) * 900
    + quarter_seconds_remaining
)

half_end_quarter = 2 if qtr <= 2 else 4

half_seconds_remaining = (
    (half_end_quarter - qtr) * 900
    + quarter_seconds_remaining
)

score_differential = st.sidebar.slider(
    "Score Differential",
    -50, 50, -7
)

posteam_timeouts_remaining = st.sidebar.slider(
    "Offensive Timeouts",
    0, 3, 2
)

defteam_timeouts_remaining = st.sidebar.slider(
    "Defensive Timeouts",
    0, 3, 2
)

goal_to_go = int(ydstogo == yardline_100)

# %% Team Information

import pandas as pd
from pathlib import Path


@st.cache_data
def load_team_data():

    return pd.read_csv(
        TEAM_DATA_PATH
    )

    return pd.read_csv(path)


team_data = load_team_data()


def get_team_info(team):

    selection = team_data[
        team_data["team_abbr"] == team
    ]

    if selection.empty:

        return {
            "team_name": team,
            "team_color": "#243952",
            "team_color2": "#FFFFFF",
        }

    return selection.iloc[0].to_dict()


offense_info = get_team_info(posteam)
defense_info = get_team_info(defteam)

# %% In-Game Features

with st.expander("In-Game Statistics"):

    col1, col2 = st.columns(2)

    with col1:

        prior_game_plays = st.number_input(
            "Previous Offensive Plays",
            min_value=0,
            max_value=150,
            value=40
        )

        in_game_pass_rate = st.slider(
            "In-Game Pass Rate (%)",
            0, 100, 60
        ) / 100

        if prior_game_plays == 0:
            previous_play_pass = -1
            in_game_pass_rate = 0.5
        else:
            previous_play = st.selectbox(
                "Previous Play",
                ["run", "pass"]
            )

            previous_play_pass = int(
                previous_play == "pass"
            )

    with col2:

        prior_drive_plays = st.number_input(
            "Previous Drive Plays",
            min_value=0,
            max_value=min(30, prior_game_plays),
            value=min(4, prior_game_plays)
        )

        drive_pass_rate = st.slider(
            "Current Drive Pass Rate (%)",
            0, 100, 50
        ) / 100

        previous_yards_gained = st.number_input(
            "Previous Yards Gained in Drive",
            min_value=-30,
            max_value=99,
            value=3
        )

        if prior_drive_plays == 0:
            drive_pass_rate = 0.5
            previous_yards_gained = 0

# %% Historical Features

import pandas as pd
from pathlib import Path

@st.cache_data
def load_historical_stats():

    return pd.read_csv(
        HISTORICAL_STATS_PATH
    )

    return pd.read_csv(path)


historical_stats = load_historical_stats()


# Determine distance category

def get_distance_category(ydstogo):

    if ydstogo <= 3:
        return "Short"

    elif ydstogo <= 6:
        return "Medium"

    elif ydstogo <= 10:
        return "Long"

    elif ydstogo <= 16:
        return "Very Long"

    else:
        return "Parkplatz"


distance_category = get_distance_category(ydstogo)


# Retrieve historical team statistics

def get_team_statistics(team, role, down, distance):

    selection = historical_stats[
        (historical_stats["team"] == team) &
        (historical_stats["role"] == role) &
        (historical_stats["down"] == down) &
        (historical_stats["distance_category"] == distance)
    ]

    if selection.empty:

        return {
            "last_5_pass_rate": 0.5,
            "situational_pass_rate": 0.5,
            "samples": 0
        }

    return selection.iloc[0].to_dict()


# Offensive statistics

offense_stats = get_team_statistics(
    posteam,
    "offense",
    down,
    distance_category
)


# Defensive statistics

defense_stats = get_team_statistics(
    defteam,
    "defense",
    down,
    distance_category
)


# Historical model features

offense_pass_rate_last_5 = (
    offense_stats["last_5_pass_rate"]
)

offense_situational_pass_rate = (
    offense_stats["situational_pass_rate"]
)

defense_pass_rate_last_5 = (
    defense_stats["last_5_pass_rate"]
)

defense_situational_pass_rate = (
    defense_stats["situational_pass_rate"]
)


# Display historical statistics

with st.expander("Historical Team Statistics"):

    st.caption(
        "Automatically calculated from historical NFL data "
        f"through {historical_stats['data_through'].max()}."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader(f"{posteam} Offense")

        st.metric(
            "Pass Rate – Last 5 Games",
            f"{offense_pass_rate_last_5:.1%}"
        )

        st.metric(
            "Situational Pass Rate",
            f"{offense_situational_pass_rate:.1%}"
        )

        st.caption(
            f"{int(offense_stats['samples'])} historical plays "
            "in comparable situations"
        )

    with col2:

        st.subheader(f"{defteam} Defense")

        st.metric(
            "Opponent Pass Rate – Last 5 Games",
            f"{defense_pass_rate_last_5:.1%}"
        )

        st.metric(
            "Situational Pass Rate Allowed",
            f"{defense_situational_pass_rate:.1%}"
        )

        st.caption(
            f"{int(defense_stats['samples'])} historical plays "
            "in comparable situations"
        )

    st.write(
        f"Situation: Down {down} – {distance_category}"
    )

# %% Model Input

play = {
    "down": down,
    "ydstogo": ydstogo,
    "yardline_100": yardline_100,
    "qtr": qtr,
    "game_seconds_remaining": game_seconds_remaining,
    "half_seconds_remaining": half_seconds_remaining,
    "score_differential": score_differential,
    "posteam_timeouts_remaining": posteam_timeouts_remaining,
    "defteam_timeouts_remaining": defteam_timeouts_remaining,
    "goal_to_go": goal_to_go,
    "previous_play_pass": previous_play_pass,
    "prior_game_plays": prior_game_plays,
    "in_game_pass_rate": in_game_pass_rate,
    "prior_drive_plays": prior_drive_plays,
    "drive_pass_rate": drive_pass_rate,
    "previous_yards_gained": previous_yards_gained,
    "offense_pass_rate_last_5": offense_pass_rate_last_5,
    "defense_pass_rate_last_5": defense_pass_rate_last_5,
    "offense_situational_pass_rate": offense_situational_pass_rate,
    "defense_situational_pass_rate": defense_situational_pass_rate,
    "posteam": posteam,
    "defteam": defteam,
    "posteam_type": posteam_type
}

# %% Prediction

import matplotlib.pyplot as plt

from visualization import draw_football_field

result = predict_run_pass(play)

with prediction_panel:

    st.divider()

            # Matchup Header

    col1, col2, col3, col4, col5 = st.columns(
        [1, 3, 1, 1, 3]
    )

    with col1:

        st.html(
            team_badge(
                posteam,
                offense_info,
                size=75
            )
        )

    with col2:

        st.caption("OFFENSE")
        st.subheader(offense_info["team_name"])

    with col3:

        st.subheader("VS")

    with col4:

        st.html(
            team_badge(
                defteam,
                defense_info,
                size=75
            )
        )

    with col5:

        st.caption("DEFENSE")
        st.subheader(defense_info["team_name"])

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Down & Distance", f"{down} & {ydstogo}")
    col2.metric("Quarter", f"Q{qtr}")
    col3.metric("Time Remaining", f"{minutes:02d}:{seconds:02d}")
    col4.metric("Score Differential", f"{score_differential:+d}")

    from interactive_field import football_field

    def update_yardline():

        new_yardline = st.session_state[
            "football_field"
        ].get("move")

        if new_yardline is not None:

            st.session_state.yardline_input = int(
                new_yardline
            )

    football_field(
        key="football_field",

        data={
            "yardline": int(yardline_100),
            "ydstogo": int(ydstogo),
            "posteam": posteam,
            "defteam": defteam,
            "offense_color": offense_info["team_color"],
            "defense_color": defense_info["team_color"]
        },

        on_move_change=update_yardline
    )

    st.caption(
        "Click or drag the football to change field position."
    )

    # Model prediction
    st.subheader("Playcall Prediction")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Predicted Play",
        result["prediction"].upper()
    )

    col2.metric(
        "Pass Probability",
        f'{result["pass_probability"]:.1%}'
    )

    col3.metric(
        "Run Probability",
        f'{result["run_probability"]:.1%}'
    )

    st.write("Pass Probability")
    st.progress(result["pass_probability"])

    st.write("Run Probability")
    st.progress(result["run_probability"])

    confidence = result["confidence"]

    if confidence >= 0.9:
        st.success(f"High Confidence: {confidence:.1%}")

    elif confidence >= 0.7:
        st.info(f"Moderate Confidence: {confidence:.1%}")

    else:
        st.warning(f"Low Confidence: {confidence:.1%}")

    st.caption(
        "Prediction is conditional on a run or pass play."
    )

    with st.expander("Individual Model Predictions"):

        col1, col2 = st.columns(2)

        col1.metric(
            "Random Forest – Pass",
            f'{result["rf_probability"]:.1%}'
        )

        col2.metric(
            "XGBoost – Pass",
            f'{result["xgb_probability"]:.1%}'
        )

    st.divider()

# %% Model Explainability

from explainability import (
    explain_prediction,
    plot_feature_contributions
)

with prediction_panel:

    st.divider()

    st.subheader("Model Explainability")

    show_explanation = st.checkbox(
        "Show SHAP Explanation",
        value=True
    )

    if show_explanation:

        explanation = explain_prediction(play)

        fig = plot_feature_contributions(
            explanation,
            max_features=10
        )

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Blue: favors pass | Orange: favors run"
        )

        st.caption(
            "SHAP explains the XGBoost component "
            "of the final ensemble."
        )

        with st.expander("Detailed SHAP Waterfall"):

            import shap

            shap.plots.waterfall(
                explanation,
                max_display=12,
                show=False
            )

            st.pyplot(plt.gcf())
            plt.close()

# %% Model Performance

st.divider()

st.subheader("Model Performance – 2026 Test Dataset")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "72.81%")
col2.metric("ROC-AUC", "0.8083")
col3.metric("Log Loss", "0.5136")
col4.metric("Brier Score", "0.1737")

st.caption(
    "Evaluated on 27,263 plays from 223 games "
    "in the 2026 NFL season."
)

with st.expander("Model Details"):

    st.markdown("""
    - Random Forest + XGBoost Ensemble
    - Equal model weighting (50/50)
    - 2023–2025 training and validation data
    - Independent 2026 test dataset
    - 23 input features
    - Historical and in-game playcalling tendencies
    """)

with st.expander("Model Input Data"):
    st.json(play)