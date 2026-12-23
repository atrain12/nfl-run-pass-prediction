# %% Imports

from pathlib import Path


# %% Project Directories

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
FIGURE_DIR = BASE_DIR / "figures"
TEST_DIR = BASE_DIR / "tests"


# %% Dataset Paths

HISTORICAL_DATA_PATH = (
    DATA_DIR / "nfl_pbp_2023_2025_reduced.parquet"
)

TEST_DATA_PATH = (
    DATA_DIR / "nfl_pbp_2026_cutoff_2026-12-21.parquet"
)

REPLAY_DATA_PATH = (
    DATA_DIR / "historical_replay_2026.parquet"
)

HISTORICAL_STATS_PATH = (
    DATA_DIR / "historical_team_stats.csv"
)

TEAM_DATA_PATH = (
    DATA_DIR / "team_data.csv"
)


# %% Model Paths

RF_MODEL_PATH = (
    MODEL_DIR / "random_forest_final.joblib"
)

XGB_MODEL_PATH = (
    MODEL_DIR / "xgboost_final.joblib"
)

NN_MODEL_PATH = (
    MODEL_DIR / "neural_network_final.pt"
)

NN_PREPROCESSOR_PATH = (
    MODEL_DIR / "neural_network_preprocessing.joblib"
)


# %% Project Configuration

TRAINING_SEASONS = [2023, 2024, 2025]

TEST_SEASON = 2026

TEST_CUTOFF = "2026-12-21"

RANDOM_STATE = 42

CLASSIFICATION_THRESHOLD = 0.5