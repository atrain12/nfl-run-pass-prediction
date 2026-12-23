# %% Imports

import pandas as pd
import numpy as np

from feature_engineering import (
    build_features,
    features
)


# %% Synthetic Test Dataset

def create_test_data():

    return pd.DataFrame({
        "game_id": ["G1", "G1", "G1", "G2", "G2"],
        "game_date": [
            "2025-09-01",
            "2025-09-01",
            "2025-09-01",
            "2025-09-08",
            "2025-09-08"
        ],
        "play_id": [1, 2, 3, 1, 2],
        "posteam": ["KC"] * 5,
        "defteam": ["BUF"] * 5,
        "drive": [1, 1, 1, 1, 1],
        "play_type": ["pass", "run", "run", "run", "pass"],
        "qb_scramble": [0, 0, 1, 0, 0],
        "yards_gained": [5, 3, 8, 2, 10],
        "down": [1, 1, 1, 1, 1],
        "ydstogo": [10, 10, 10, 10, 10]
    })


# %% Test Feature Definitions

def test_feature_count():

    assert len(features) == 23
    assert len(set(features)) == 23


# %% Test Target Definition

def test_scramble_classification():

    df = build_features(
        create_test_data()
    )

    assert df["target"].tolist() == [
        "pass",
        "run",
        "pass",
        "run",
        "pass"
    ]


# %% Test In-Game Features

def test_in_game_features():

    df = build_features(
        create_test_data()
    )

    game1 = df[
        df["game_id"] == "G1"
    ]

    assert game1["prior_game_plays"].tolist() == [
        0, 1, 2
    ]

    assert game1["previous_play_pass"].tolist() == [
        -1, 1, 0
    ]

    np.testing.assert_allclose(
        game1["in_game_pass_rate"],
        [0.5, 1.0, 0.5]
    )

    np.testing.assert_allclose(
        game1["previous_yards_gained"],
        [0, 5, 3]
    )


# %% Test Historical Features

def test_historical_features():

    df = build_features(
        create_test_data()
    )

    game2 = df[
        df["game_id"] == "G2"
    ]

    expected_pass_rate = 2 / 3

    np.testing.assert_allclose(
        game2["offense_pass_rate_last_5"],
        expected_pass_rate
    )

    np.testing.assert_allclose(
        game2["defense_pass_rate_last_5"],
        expected_pass_rate
    )

    np.testing.assert_allclose(
        game2["offense_situational_pass_rate"],
        expected_pass_rate
    )


# %% Test Future Data Leakage

def test_no_future_leakage():

    raw = create_test_data()

    original = build_features(raw)

    modified = raw.copy()

    # Change a future play

    modified.loc[
        (modified["game_id"] == "G2") &
        (modified["play_id"] == 2),
        "play_type"
    ] = "run"

    recalculated = build_features(
        modified
    )

    columns = [
        "previous_play_pass",
        "prior_game_plays",
        "in_game_pass_rate",
        "prior_drive_plays",
        "drive_pass_rate",
        "previous_yards_gained",
        "offense_pass_rate_last_5",
        "defense_pass_rate_last_5",
        "offense_situational_pass_rate",
        "defense_situational_pass_rate"
    ]

    # Features of earlier plays must not change

    pd.testing.assert_frame_equal(
        original[columns].iloc[:4],
        recalculated[columns].iloc[:4]
    )

    # The current play's target must not affect
    # its own predictive features

    pd.testing.assert_series_equal(
        original[columns].iloc[4],
        recalculated[columns].iloc[4]
    )