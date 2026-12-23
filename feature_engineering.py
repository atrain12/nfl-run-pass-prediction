# %% Imports

import pandas as pd
import numpy as np


# %% Feature Definitions

numerical_features = [
    "down",
    "ydstogo",
    "yardline_100",
    "qtr",
    "game_seconds_remaining",
    "half_seconds_remaining",
    "score_differential",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "goal_to_go",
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

categorical_features = [
    "posteam",
    "defteam",
    "posteam_type"
]

features = numerical_features + categorical_features

# %% Data Cleaning

def clean_data(df):

    df_clean = df[
        df["play_type"].isin(["pass", "run"])
    ].copy()

    # Target definition

    df_clean["target"] = df_clean["play_type"]

    df_clean.loc[
        df_clean["qb_scramble"] == 1,
        "target"
    ] = "pass"

    # Remove invalid downs

    df_clean = df_clean[
        df_clean["down"].isin([1, 2, 3, 4])
    ].copy()

    return df_clean

# %% In-Game Feature Engineering

def add_in_game_features(df):

    df = df.sort_values(
        ["game_id", "play_id"]
    ).copy()

    df["is_pass"] = (
        df["target"] == "pass"
    ).astype(int)

    game_group = df.groupby(
        ["game_id", "posteam"]
    )

    drive_group = df.groupby(
        ["game_id", "posteam", "drive"]
    )

    df["previous_play_pass"] = (
        game_group["is_pass"].shift(1).fillna(-1)
    )

    df["prior_game_plays"] = game_group.cumcount()

    df["prior_game_passes"] = (
        game_group["is_pass"].cumsum()
        - df["is_pass"]
    )

    df["in_game_pass_rate"] = (
        df["prior_game_passes"]
        / df["prior_game_plays"]
    ).fillna(0.5)

    df["prior_drive_plays"] = drive_group.cumcount()

    df["prior_drive_passes"] = (
        drive_group["is_pass"].cumsum()
        - df["is_pass"]
    )

    df["drive_pass_rate"] = (
        df["prior_drive_passes"]
        / df["prior_drive_plays"]
    ).fillna(0.5)

    df["previous_yards_gained"] = (
        drive_group["yards_gained"]
        .shift(1)
        .fillna(0)
    )

    return df

# %% Historical Pass Rates

def calculate_historical_pass_rate(
    df,
    team_column,
    feature_name
):

    game_stats = df.groupby(
        [team_column, "game_id", "game_date"],
        as_index=False
    ).agg(
        passes=("is_pass", "sum"),
        plays=("is_pass", "size")
    )

    game_stats = game_stats.sort_values(
        [team_column, "game_date", "game_id"]
    )

    team_group = game_stats.groupby(team_column)

    game_stats["prior_passes"] = (
        team_group["passes"].transform(
            lambda x: x.shift(1).rolling(
                window=5,
                min_periods=1
            ).sum()
        )
    )

    game_stats["prior_plays"] = (
        team_group["plays"].transform(
            lambda x: x.shift(1).rolling(
                window=5,
                min_periods=1
            ).sum()
        )
    )

    game_stats[feature_name] = (
        game_stats["prior_passes"]
        / game_stats["prior_plays"]
    ).fillna(0.5)

    return game_stats[
        [team_column, "game_id", feature_name]
    ]


def add_historical_features(df):

    for team_column, feature_name in [
        ("posteam", "offense_pass_rate_last_5"),
        ("defteam", "defense_pass_rate_last_5")
    ]:

        history = calculate_historical_pass_rate(
            df,
            team_column,
            feature_name
        )

        df = df.drop(
            columns=[feature_name],
            errors="ignore"
        )

        df = df.merge(
            history,
            on=[team_column, "game_id"],
            how="left",
            validate="many_to_one"
        )

    return df

# %% Situational Pass Rates

def calculate_situational_pass_rate(
    df,
    team_column,
    feature_name,
    prior_column
):

    group_columns = [
        team_column,
        "down",
        "distance_category"
    ]

    game_stats = df.groupby(
        group_columns + ["game_id", "game_date"],
        observed=True,
        as_index=False
    ).agg(
        passes=("is_pass", "sum"),
        plays=("is_pass", "size")
    )

    game_stats = game_stats.sort_values(
        group_columns + ["game_date", "game_id"]
    )

    situation_group = game_stats.groupby(
        group_columns,
        observed=True
    )

    game_stats["prior_passes"] = (
        situation_group["passes"].cumsum()
        - game_stats["passes"]
    )

    game_stats["prior_plays"] = (
        situation_group["plays"].cumsum()
        - game_stats["plays"]
    )

    merge_columns = group_columns + ["game_id"]

    df = df.drop(
        columns=[feature_name],
        errors="ignore"
    )

    df = df.merge(
        game_stats[
            merge_columns
            + ["prior_passes", "prior_plays"]
        ],
        on=merge_columns,
        how="left",
        validate="many_to_one"
    )

    alpha = 20

    df[feature_name] = (
        df["prior_passes"]
        + alpha * df[prior_column]
    ) / (
        df["prior_plays"] + alpha
    )

    df[feature_name] = (
        df[feature_name].fillna(df[prior_column])
    )

    df = df.drop(
        columns=["prior_passes", "prior_plays"]
    )

    return df


def add_situational_features(df):

    df["distance_category"] = pd.cut(
        df["ydstogo"],
        bins=[0, 3, 6, 10, 16, np.inf],
        labels=[
            "Short",
            "Medium",
            "Long",
            "Very Long",
            "Parkplatz"
        ],
        include_lowest=True
    )

    df = calculate_situational_pass_rate(
        df,
        "posteam",
        "offense_situational_pass_rate",
        "offense_pass_rate_last_5"
    )

    df = calculate_situational_pass_rate(
        df,
        "defteam",
        "defense_situational_pass_rate",
        "defense_pass_rate_last_5"
    )

    return df

# %% Complete Feature Engineering Pipeline

def build_features(raw_df):

    df = clean_data(raw_df)

    df = add_in_game_features(df)

    df = add_historical_features(df)

    df = add_situational_features(df)

    return df