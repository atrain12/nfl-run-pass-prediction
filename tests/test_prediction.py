# %% Imports

import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    log_loss,
    roc_auc_score,
    brier_score_loss
)

from config import (
    REPLAY_DATA_PATH,
    RF_MODEL_PATH,
    XGB_MODEL_PATH
)

from prediction import predict_run_pass
from feature_engineering import features
from replay import calculate_game_predictions


# %% Test Model Files

def test_model_files_exist():

    assert RF_MODEL_PATH.exists()
    assert XGB_MODEL_PATH.exists()


# %% Test Replay Dataset

def test_replay_dataset():

    df = pd.read_parquet(
        REPLAY_DATA_PATH
    )

    assert len(df) == 27263

    assert df["game_id"].nunique() == 223

    assert df[features].notna().all().all()

    assert not df.duplicated(
        ["game_id", "play_id"]
    ).any()


# %% Test Scoreboard

def test_scoreboard():

    df = pd.read_parquet(
        REPLAY_DATA_PATH
    )

    home_diff = (
        df["total_home_score"]
        - df["total_away_score"]
    )

    expected_diff = home_diff.where(
        df["posteam"] == df["home_team"],
        -home_diff
    )

    np.testing.assert_array_equal(
        expected_diff,
        df["score_differential"]
    )


# %% Test Prediction Engine

def test_prediction():

    df = pd.read_parquet(
        REPLAY_DATA_PATH
    )

    play = df[features].iloc[0]

    result = predict_run_pass(play)

    assert result["prediction"] in [
        "run", "pass"
    ]

    assert 0 <= result["pass_probability"] <= 1

    assert 0 <= result["run_probability"] <= 1

    assert np.isclose(
        result["pass_probability"]
        + result["run_probability"],
        1
    )

    assert np.isclose(
        result["pass_probability"],
        (
            result["rf_probability"]
            + result["xgb_probability"]
        ) / 2
    )


# %% Test Single vs. Batch Predictions

def test_batch_predictions():

    df = pd.read_parquet(
        REPLAY_DATA_PATH
    ).head(5)

    batch_probs = calculate_game_predictions(df)

    individual_probs = [
        predict_run_pass(row)["pass_probability"]
        for _, row in df[features].iterrows()
    ]

    np.testing.assert_allclose(
        batch_probs,
        individual_probs,
        rtol=1e-10,
        atol=1e-10
    )


# %% Test Reproducibility

def test_model_performance():

    df = pd.read_parquet(
        REPLAY_DATA_PATH
    )

    probabilities = calculate_game_predictions(df)

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    y = (
        df["actual_play"] == "pass"
    ).astype(int)

    assert np.isclose(
        accuracy_score(y, predictions),
        0.728130,
        rtol=0,
        atol=1e-6
    )

    assert np.isclose(
        log_loss(y, probabilities),
        0.513643,
        rtol=0,
        atol=1e-6
    )

    assert np.isclose(
        roc_auc_score(y, probabilities),
        0.808332,
        rtol=0,
        atol=1e-6
    )

    assert np.isclose(
        brier_score_loss(y, probabilities),
        0.173736,
        rtol=0,
        atol=1e-6
    )