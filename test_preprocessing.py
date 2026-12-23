# %% Imports
import nflreadpy as nfl
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

# %% Test Data Collection

from config import (
    HISTORICAL_DATA_PATH,
    TEST_DATA_PATH
)

df_history = pd.read_parquet(
    HISTORICAL_DATA_PATH
)

df_2026 = pd.read_parquet(
    TEST_DATA_PATH
)

df = pd.concat(
    [df_history, df_2026],
    ignore_index=True
)

print("Historical data:", df_history.shape)
print("Test data:", df_2026.shape)
print("Combined dataset:", df.shape)

# %% Feature Engineering

from feature_engineering import (
    build_features,
    numerical_features,
    categorical_features,
    features
)

df_clean = build_features(df)

X = df_clean[features].copy()
y = df_clean["target"].copy()

print("Cleaned dataset:", df_clean.shape)
print("Numerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))
print("Total features:", len(features))
print("Missing values:", X.isna().sum().sum())

# %% Independent Test Dataset

test_mask = df_clean["season"] == 2026

X_test = X.loc[test_mask].copy()
y_test = y.loc[test_mask].copy()

y_test_binary = (
    y_test == "pass"
).astype(int)

print("Test dataset:", X_test.shape)

print("\nMissing values:")
print(X_test.isna().sum())

print("\nTarget distribution:")
print(y_test.value_counts())

print("\nTarget distribution (%):")
print(y_test.value_counts(normalize=True) * 100)

print("\nNumber of games:")
print(df_clean.loc[test_mask, "game_id"].nunique())

# %% Data Leakage Audit

import numpy as np
import pandas as pd

# Sort the cleaned dataset

audit_df = df_clean.sort_values(
    ["game_date", "game_id", "play_id"]
).copy()

audit_df["game_date"] = pd.to_datetime(
    audit_df["game_date"]
)

# Check dataset integrity

assert not audit_df.duplicated(
    ["game_id", "play_id"]
).any()

assert audit_df[features].notna().all().all()

print("Dataset integrity: PASSED")


# Check chronological splits

train = audit_df[
    (audit_df["season"] < 2025) |
    (
        (audit_df["season"] == 2025) &
        (audit_df["week"] <= 13)
    )
]

validation = audit_df[
    (audit_df["season"] == 2025) &
    (audit_df["week"] > 13)
]

test = audit_df[
    audit_df["season"] == 2026
]

assert (
    train["game_date"].max()
    < validation["game_date"].min()
)

assert (
    validation["game_date"].max()
    < test["game_date"].min()
)

assert set(train["game_id"]).isdisjoint(
    validation["game_id"]
)

assert set(validation["game_id"]).isdisjoint(
    test["game_id"]
)

assert set(train["game_id"]).isdisjoint(
    test["game_id"]
)

print("Chronological split: PASSED")


# Check that a team does not play multiple games
# on the same calendar date

for team_column in ["posteam", "defteam"]:

    games_per_date = (
        audit_df.groupby(
            [team_column, "game_date"]
        )["game_id"].nunique()
    )

    assert games_per_date.le(1).all()

print("Historical game ordering: PASSED")


# Randomly select 100 test plays

sample = test.sample(
    n=100,
    random_state=42
)


# Validate each individual play

for _, row in sample.iterrows():

    # Previous offensive plays in this game

    previous_game_plays = audit_df[
        (audit_df["game_id"] == row["game_id"]) &
        (audit_df["posteam"] == row["posteam"]) &
        (audit_df["play_id"] < row["play_id"])
    ].sort_values("play_id")

    # Previous offensive plays in this drive

    previous_drive_plays = previous_game_plays[
        previous_game_plays["drive"] == row["drive"]
    ]

    # Previous play type

    expected_previous_play = (
        int(previous_game_plays.iloc[-1]["target"] == "pass")
        if len(previous_game_plays) > 0
        else -1
    )

    assert (
        expected_previous_play
        == row["previous_play_pass"]
    )

    # Previous play counts

    assert (
        len(previous_game_plays)
        == row["prior_game_plays"]
    )

    assert (
        len(previous_drive_plays)
        == row["prior_drive_plays"]
    )

    # In-game pass rate

    expected_game_rate = (
        (previous_game_plays["target"] == "pass").mean()
        if len(previous_game_plays) > 0
        else 0.5
    )

    # Drive pass rate

    expected_drive_rate = (
        (previous_drive_plays["target"] == "pass").mean()
        if len(previous_drive_plays) > 0
        else 0.5
    )

    assert np.isclose(
        expected_game_rate,
        row["in_game_pass_rate"]
    )

    assert np.isclose(
        expected_drive_rate,
        row["drive_pass_rate"]
    )

    # Previous yards gained

    expected_yards = (
        previous_drive_plays.iloc[-1]["yards_gained"]
        if len(previous_drive_plays) > 0
        else 0
    )

    if pd.isna(expected_yards):
        expected_yards = 0

    assert np.isclose(
        expected_yards,
        row["previous_yards_gained"]
    )

    # Historical offense and defense features

    for role, team_column in [
        ("offense", "posteam"),
        ("defense", "defteam")
    ]:

        historical_plays = audit_df[
            (audit_df[team_column] == row[team_column]) &
            (audit_df["game_date"] < row["game_date"])
        ]

        # Select previous five games

        last_five_ids = (
            historical_plays[
                ["game_id", "game_date"]
            ]
            .drop_duplicates()
            .sort_values(["game_date", "game_id"])
            .tail(5)["game_id"]
        )

        last_five_plays = historical_plays[
            historical_plays["game_id"].isin(
                last_five_ids
            )
        ]

        expected_last_five_rate = (
            (last_five_plays["target"] == "pass").mean()
            if len(last_five_plays) > 0
            else 0.5
        )

        assert np.isclose(
            expected_last_five_rate,
            row[f"{role}_pass_rate_last_5"]
        )

        # Comparable historical situations

        comparable_plays = historical_plays[
            (historical_plays["down"] == row["down"]) &
            (
                historical_plays["distance_category"]
                == row["distance_category"]
            )
        ]

        passes = (
            comparable_plays["target"] == "pass"
        ).sum()

        plays = len(comparable_plays)

        expected_situational_rate = (
            passes + 20 * expected_last_five_rate
        ) / (plays + 20)

        assert np.isclose(
            expected_situational_rate,
            row[f"{role}_situational_pass_rate"]
        )


print("Previous play features: PASSED")
print("In-game features: PASSED")
print("Historical team features: PASSED")
print("Situational team features: PASSED")

print("\nDATA LEAKAGE AUDIT PASSED")
print("Verified test samples:", len(sample))

# %% Feature Engineering Regression Test

import importlib
import feature_engineering

importlib.reload(feature_engineering)

from feature_engineering import (
    build_features,
    features as refactored_features
)

# Calculate features with new module

df_refactored = build_features(df)

# Verify feature definitions

assert features == refactored_features

# Verify row counts

assert len(df_clean) == len(df_refactored)

# Verify all model features and targets

check_columns = [
    "game_id",
    "play_id",
    "target"
] + features

pd.testing.assert_frame_equal(
    df_clean[check_columns].reset_index(drop=True),
    df_refactored[check_columns].reset_index(drop=True),
    check_exact=True
)

print("Feature definitions: PASSED")
print("Row count: PASSED")
print("Chronological order: PASSED")
print("Feature values: PASSED")
print("Target values: PASSED")

print("\nREFACTORING VERIFICATION PASSED")

print(
    "Verified rows:",
    len(df_refactored)
)

# %% Save Test Dataset Snapshot

df_2026.to_parquet(
    "nfl_pbp_2026_cutoff_2026-12-21.parquet",
    index=False
)
# %%
