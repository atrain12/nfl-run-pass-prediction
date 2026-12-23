# %% Imports
import nflreadpy as nfl
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from config import (
    HISTORICAL_DATA_PATH,
    TRAINING_SEASONS
)

# %% Data Collection
from pathlib import Path
from nflreadpy.config import update_config

# Disable internal memory caching
update_config(cache_mode="off")

seasons = TRAINING_SEASONS

# Select only necessary columns
columns = [
    "season",
    "week",
    "game_id",
    "game_date",
    "play_id",
    "drive",
    "play_type",
    "qb_scramble",
    "sack",
    "yards_gained",
    "desc",
    "two_point_attempt",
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
    "posteam",
    "defteam",
    "posteam_type"
]

file_path = HISTORICAL_DATA_PATH

if file_path.exists():

    print("Loading locally stored data...")
    df = pd.read_parquet(file_path)

else:

    season_data = []

    for season in seasons:

        print(f"Downloading season {season}...")

        df_season = (
            nfl.load_pbp(season)
            .select(columns)
            .to_pandas()
        )

        season_data.append(df_season)

    df = pd.concat(season_data, ignore_index=True)

    del season_data, df_season

    df.to_parquet(file_path, index=False)

    print("Data saved successfully.")

print(f"Dataset shape: {df.shape}")
print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
print(df["season"].value_counts())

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

# %% Train Validation Split

train_mask = (
    (df_clean["season"] < 2025) |
    (
        (df_clean["season"] == 2025) &
        (df_clean["week"] <= 13)
    )
)

val_mask = (
    (df_clean["season"] == 2025) &
    (df_clean["week"] > 13)
)

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_val = X.loc[val_mask]
y_val = y.loc[val_mask]

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)

print(y_train.value_counts(normalize=True) * 100)
print(y_val.value_counts(normalize=True) * 100)

# %% One-Hot-Encoding
preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ]
)

X_train_encoded = preprocessor.fit_transform(X_train)
X_val_encoded = preprocessor.transform(X_val)

print(X.isna().sum())
print(X.shape)

print(X_train_encoded.shape)
print(X_val_encoded.shape)
print(preprocessor.get_feature_names_out())

# %%
