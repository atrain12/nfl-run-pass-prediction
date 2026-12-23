# %% Imports
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    log_loss,
    roc_auc_score,
    brier_score_loss,
    classification_report
)

from sklearn.calibration import calibration_curve

from test_preprocessing import X_test, y_test

from config import (
    RF_MODEL_PATH,
    XGB_MODEL_PATH,
    NN_MODEL_PATH,
    NN_PREPROCESSOR_PATH,
    REPLAY_DATA_PATH,
    HISTORICAL_STATS_PATH
)

y_test_binary = (y_test == "pass").astype(int)

# %% Random Forest Predictions

rf_bundle = joblib.load(
    RF_MODEL_PATH
)

rf_model = rf_bundle["model"]

rf_X_test = rf_bundle["preprocessor"].transform(X_test)

rf_X_test = rf_X_test[:, rf_bundle["feature_mask"]]

pass_index = list(rf_model.classes_).index("pass")

rf_test_probs = rf_model.predict_proba(
    rf_X_test
)[:, pass_index]

print("Random Forest predictions:", rf_test_probs.shape)

# %% XGBoost Predictions

xgb_bundle = joblib.load(
    XGB_MODEL_PATH
)

xgb_model = xgb_bundle["model"]

xgb_X_test = xgb_bundle["preprocessor"].transform(X_test)

xgb_X_test = xgb_X_test[:, xgb_bundle["feature_mask"]]

if hasattr(xgb_X_test, "toarray"):
    xgb_X_test = xgb_X_test.toarray()

xgb_X_test = xgb_X_test.astype(np.float32)

xgb_test_probs = xgb_model.predict_proba(
    xgb_X_test
)[:, 1]

print("XGBoost predictions:", xgb_test_probs.shape)

# %% Neural Network Predictions

class RunPassNetwork(nn.Module):

    def __init__(self, input_size, dropout=0.15):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


nn_checkpoint = torch.load(
    NN_MODEL_PATH,
    map_location="cpu"
)

nn_bundle = joblib.load(
    NN_PREPROCESSOR_PATH

)

nn_model = RunPassNetwork(
    input_size=nn_checkpoint["input_size"],
    dropout=nn_checkpoint["dropout"]
)

nn_model.load_state_dict(
    nn_checkpoint["model_state_dict"]
)

nn_X_test = nn_bundle["preprocessor"].transform(X_test)

if hasattr(nn_X_test, "toarray"):
    nn_X_test = nn_X_test.toarray()

nn_X_test = nn_X_test.astype(np.float32)

n_numerical = nn_bundle["n_numerical"]

nn_X_test[:, :n_numerical] = (
    nn_bundle["scaler"].transform(
        nn_X_test[:, :n_numerical]
    )
)

nn_X_test_tensor = torch.tensor(
    nn_X_test,
    dtype=torch.float32
)

nn_model.eval()

with torch.no_grad():
    logits = nn_model(nn_X_test_tensor)
    nn_test_probs = torch.sigmoid(logits).numpy().ravel()

print("Neural Network predictions:", nn_test_probs.shape)

# %% Ensemble Predictions

rf_xgb_test_probs = (
    rf_test_probs + xgb_test_probs
) / 2

rf_xgb_nn_test_probs = (
    rf_test_probs + xgb_test_probs + nn_test_probs
) / 3

test_predictions = {
    "Random Forest": rf_test_probs,
    "XGBoost": xgb_test_probs,
    "Neural Network": nn_test_probs,
    "RF + XGBoost": rf_xgb_test_probs,
    "RF + XGB + NN": rf_xgb_nn_test_probs
}

# %% Final Test Evaluation

def expected_calibration_error(y_true, y_prob, n_bins=10):

    calibration_df = pd.DataFrame({
        "target": np.asarray(y_true),
        "probability": y_prob
    })

    calibration_df["bin"] = pd.qcut(
        calibration_df["probability"],
        q=n_bins,
        duplicates="drop"
    )

    ece = 0

    for _, group in calibration_df.groupby(
        "bin", observed=True
    ):
        weight = len(group) / len(calibration_df)

        ece += weight * abs(
            group["target"].mean()
            - group["probability"].mean()
        )

    return ece


test_results = []

for model_name, probabilities in test_predictions.items():

    predictions = (probabilities >= 0.5).astype(int)

    test_results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(
            y_test_binary, predictions
        ),
        "Log Loss": log_loss(
            y_test_binary, probabilities
        ),
        "ROC-AUC": roc_auc_score(
            y_test_binary, probabilities
        ),
        "Brier Score": brier_score_loss(
            y_test_binary, probabilities
        ),
        "ECE": expected_calibration_error(
            y_test_binary, probabilities
        )
    })

test_results_df = pd.DataFrame(test_results)

test_results_df = test_results_df.sort_values(
    "Log Loss"
).reset_index(drop=True)

print(test_results_df.to_string(index=False))

# %% Test Calibration Comparison

plt.figure(figsize=(9, 9))

for model_name, probabilities in test_predictions.items():

    actual, predicted = calibration_curve(
        y_test_binary,
        probabilities,
        n_bins=10,
        strategy="quantile"
    )

    plt.plot(
        predicted,
        actual,
        marker="o",
        label=model_name
    )

plt.plot(
    [0, 1],
    [0, 1],
    "k--",
    label="Perfect Calibration"
)

plt.xlabel("Predicted Pass Probability")
plt.ylabel("Actual Pass Frequency")
plt.title("2026 Test Dataset – Model Calibration")
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# %% Final Ensemble Classification Report

final_test_preds = (
    rf_xgb_test_probs >= 0.5
).astype(int)

print(classification_report(
    y_test_binary,
    final_test_preds,
    labels=[0, 1],
    target_names=["run", "pass"]
))

# %% Install SHAP
#%pip install shap

# %% SHAP Analysis – XGBoost

import shap

# Select 1000 representative random test samples
rng = np.random.default_rng(42)

sample_indices = rng.choice(
    len(X_test),
    size=1000,
    replace=False
)

feature_names = (
    xgb_bundle["preprocessor"]
    .get_feature_names_out()
)

feature_names = feature_names[
    xgb_bundle["feature_mask"]
]

X_shap = pd.DataFrame(
    xgb_X_test[sample_indices],
    columns=feature_names
)

# Calculate SHAP values
explainer = shap.TreeExplainer(xgb_model)

shap_values = explainer(X_shap)

print("SHAP values shape:", shap_values.shape)

# Global feature importance
shap.plots.bar(
    shap_values,
    max_display=20
)

# Feature impact and direction
shap.plots.beeswarm(
    shap_values,
    max_display=20
)

# %% SHAP Local Explainability

situations = {
    "1st and 10": (
        (X_shap["num__down"] == 1) &
        (X_shap["num__ydstogo"] == 10)
    ),

    "3rd and Short": (
        (X_shap["num__down"] == 3) &
        (X_shap["num__ydstogo"] <= 2)
    ),

    "3rd and Long": (
        (X_shap["num__down"] == 3) &
        (X_shap["num__ydstogo"] >= 8)
    ),

    "4th and Short": (
        (X_shap["num__down"] == 4) &
        (X_shap["num__ydstogo"] <= 2)
    )
}

sample_probs = xgb_test_probs[sample_indices]

for situation, mask in situations.items():

    matching_indices = np.flatnonzero(mask)

    if len(matching_indices) == 0:
        print(f"No samples found for {situation}")
        continue

    # Select a sample close to the median prediction
    median_prob = np.median(
        sample_probs[matching_indices]
    )

    idx = matching_indices[
        np.argmin(
            np.abs(
                sample_probs[matching_indices] - median_prob
            )
        )
    ]

    original_idx = sample_indices[idx]

    play = X_test.iloc[original_idx]

    print("\n" + "=" * 60)
    print(situation)
    print("=" * 60)

    print("Offense:", play["posteam"])
    print("Defense:", play["defteam"])
    print("Down:", play["down"])
    print("Yards to go:", play["ydstogo"])
    print("Score Differential:", play["score_differential"])
    print("Quarter:", play["qtr"])
    print("Actual Play:", y_test.iloc[original_idx])

    print(
        f"Pass Probability: "
        f"{sample_probs[idx]:.2%}"
    )

    print(
        f"Run Probability: "
        f"{1 - sample_probs[idx]:.2%}"
    )

    shap.plots.waterfall(
        shap_values[idx],
        max_display=12
    )

# %% Situational Error Analysis

df_eval = X_test.copy().reset_index(drop=True)

df_eval["actual"] = y_test.to_numpy()

df_eval["pass_probability"] = rf_xgb_test_probs

df_eval["predicted"] = np.where(
    df_eval["pass_probability"] >= 0.5,
    "pass",
    "run"
)

df_eval["correct"] = (
    df_eval["actual"] == df_eval["predicted"]
)

df_eval["actual_pass"] = (
    df_eval["actual"] == "pass"
).astype(int)

df_eval["confidence"] = np.maximum(
    df_eval["pass_probability"],
    1 - df_eval["pass_probability"]
)

print(df_eval.head())

# %% Performance by Down

performance_by_down = df_eval.groupby("down").agg(
    Plays=("correct", "size"),
    Accuracy=("correct", "mean"),
    Actual_Pass_Rate=("actual_pass", "mean"),
    Predicted_Pass_Rate=("pass_probability", "mean")
)

performance_by_down["Calibration_Bias"] = (
    performance_by_down["Predicted_Pass_Rate"]
    - performance_by_down["Actual_Pass_Rate"]
)

print(performance_by_down.round(4))

# %% Performance by Down and Distance

import seaborn as sns

distance_labels = [
    "Short",
    "Medium",
    "Long",
    "Very Long",
    "Parkplatz"
]

df_eval["distance_category"] = pd.cut(
    df_eval["ydstogo"],
    bins=[0, 3, 6, 10, 16, np.inf],
    labels=distance_labels,
    include_lowest=True
)

situational_accuracy = pd.crosstab(
    df_eval["down"],
    df_eval["distance_category"],
    values=df_eval["correct"],
    aggfunc="mean"
) * 100

situational_counts = pd.crosstab(
    df_eval["down"],
    df_eval["distance_category"]
)

plt.figure(figsize=(11, 6))

sns.heatmap(
    situational_accuracy,
    annot=True,
    fmt=".1f",
    cmap="RdYlGn",
    vmin=50,
    vmax=100,
    linewidths=0.5,
    cbar_kws={"label": "Accuracy (%)"}
)

plt.title("2026 Test Accuracy by Down and Distance")
plt.xlabel("Distance Category")
plt.ylabel("Down")
plt.tight_layout()
plt.show()

print("Sample Sizes:")
print(situational_counts)

# %% Confidence Analysis

df_eval["confidence_category"] = pd.cut(
    df_eval["confidence"],
    bins=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    labels=[
        "50-60%",
        "60-70%",
        "70-80%",
        "80-90%",
        "90-100%"
    ],
    include_lowest=True
)

confidence_results = df_eval.groupby(
    "confidence_category",
    observed=True
).agg(
    Plays=("correct", "size"),
    Accuracy=("correct", "mean"),
    Mean_Confidence=("confidence", "mean")
)

confidence_results["Share"] = (
    confidence_results["Plays"] / len(df_eval)
)

print(confidence_results.round(4))

# %% Confidence Visualization

confidence_results[
    ["Accuracy", "Mean_Confidence"]
].mul(100).plot(
    kind="bar",
    figsize=(10, 6),
    color=["royalblue", "orange"],
    width=0.75
)

plt.ylabel("Percentage (%)")
plt.xlabel("Prediction Confidence")
plt.title("Model Accuracy vs. Prediction Confidence")
plt.ylim(0, 105)
plt.xticks(rotation=0)
plt.legend(["Actual Accuracy", "Mean Confidence"])
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# %% High-Confidence Errors

high_confidence_errors = df_eval[
    (df_eval["confidence"] >= 0.9) &
    (~df_eval["correct"])
].sort_values(
    "confidence",
    ascending=False
)

error_features = [
    "posteam",
    "defteam",
    "down",
    "ydstogo",
    "yardline_100",
    "score_differential",
    "qtr",
    "actual",
    "predicted",
    "pass_probability",
    "confidence"
]

print(
    "Number of high-confidence errors:",
    len(high_confidence_errors)
)

print(
    high_confidence_errors[
        error_features
    ].head(20).to_string(index=False)
)

# %% Test Prediction Engine

from prediction import predict_run_pass

example_play = X_test.iloc[0]

result = predict_run_pass(example_play)

print("Prediction:", result["prediction"])
print("Actual Play:", y_test.iloc[0])

print(
    f"Pass Probability: "
    f"{result['pass_probability']:.4%}"
)

print(
    f"Run Probability: "
    f"{result['run_probability']:.4%}"
)

print("Original Probability:", rf_xgb_test_probs[0])

print(
    "Prediction Engine Correct:",
    np.isclose(
        result["pass_probability"],
        rf_xgb_test_probs[0]
    )
)
# %%
#%pip install streamlit

# %% Export Historical Team Statistics

import numpy as np
import pandas as pd

from test_preprocessing import df_clean

history = df_clean.copy()

history = df_clean.copy()

history["is_pass"] = (
    history["target"] == "pass"
).astype(int)

history["distance_category"] = pd.cut(
    history["ydstogo"],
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

history["game_date"] = pd.to_datetime(
    history["game_date"]
)

historical_stats = []

for role, team_column in [
    ("offense", "posteam"),
    ("defense", "defteam")
]:

    # Aggregate statistics per game

    game_stats = history.groupby(
        [team_column, "game_id", "game_date"]
    ).agg(
        passes=("is_pass", "sum"),
        plays=("is_pass", "size")
    ).reset_index()

    game_stats = game_stats.sort_values(
        [team_column, "game_date", "game_id"]
    )

    # Select last five games per team

    last_five_games = game_stats.groupby(
        team_column
    ).tail(5)

    last_five_stats = last_five_games.groupby(
        team_column
    )[["passes", "plays"]].sum()

    last_five_stats["pass_rate"] = (
        last_five_stats["passes"]
        / last_five_stats["plays"]
    )

    # Situational statistics

    situational_stats = history.groupby(
        [
            team_column,
            "down",
            "distance_category"
        ],
        observed=True
    ).agg(
        passes=("is_pass", "sum"),
        plays=("is_pass", "size")
    )

    for team in last_five_stats.index:

        last_5_rate = last_five_stats.loc[
            team, "pass_rate"
        ]

        for down in [1, 2, 3, 4]:

            for distance in [
                "Short",
                "Medium",
                "Long",
                "Very Long",
                "Parkplatz"
            ]:

                key = (team, down, distance)

                if key in situational_stats.index:

                    passes = situational_stats.loc[
                        key, "passes"
                    ]

                    plays = situational_stats.loc[
                        key, "plays"
                    ]

                else:
                    passes = 0
                    plays = 0

                # Same smoothing as during training

                situational_rate = (
                    passes + 20 * last_5_rate
                ) / (plays + 20)

                historical_stats.append({
                    "role": role,
                    "team": team,
                    "down": down,
                    "distance_category": distance,
                    "last_5_pass_rate": last_5_rate,
                    "situational_pass_rate": situational_rate,
                    "samples": plays,
                    "data_through": history[
                        "game_date"
                    ].max().date()
                })


historical_stats_df = pd.DataFrame(
    historical_stats
)

historical_stats_df.to_csv(
    HISTORICAL_STATS_PATH,
    index=False
)

print(historical_stats_df.head(20))
print("Shape:", historical_stats_df.shape)

# %% Export Historical Replay Dataset

import pandas as pd

from test_preprocessing import (
    df_clean,
    X_test,
    y_test
)

test_rows = df_clean.loc[
    df_clean["season"] == 2026
].copy()

# Verify identical row order

pd.testing.assert_frame_equal(
    test_rows[X_test.columns],
    X_test
)

pd.testing.assert_series_equal(
    test_rows["target"],
    y_test
)

# Model features

replay_df = X_test.copy()

# Additional game information

metadata_columns = [
    "game_id",
    "game_date",
    "week",
    "play_id",
    "desc"
]

for column in metadata_columns:

    replay_df[column] = (
        test_rows[column].to_numpy()
    )

# Actual playcall

replay_df["actual_play"] = y_test.to_numpy()

# Chronological order

replay_df = replay_df.sort_values(
    ["game_id", "play_id"]
).reset_index(drop=True)

# Export

replay_df.to_parquet(
    REPLAY_DATA_PATH,
    index=False
)

print("Replay dataset:", replay_df.shape)

print(
    "Available games:",
    replay_df["game_id"].nunique()
)

print(replay_df.head())

# %% Add Scoreboard Data to Replay Dataset

import nflreadpy as nfl
import pandas as pd

score_columns = [
    "home_team",
    "away_team",
    "total_home_score",
    "total_away_score"
]

score_data = nfl.load_pbp(2026).select(
    ["game_id", "play_id"] + score_columns
).to_pandas()

replay_df = pd.read_parquet(
    REPLAY_DATA_PATH
)

# Allow the cell to be executed repeatedly

replay_df = replay_df.drop(
    columns=score_columns,
    errors="ignore"
)

# Merge scoreboard information

replay_df = replay_df.merge(
    score_data,
    on=["game_id", "play_id"],
    how="left",
    validate="one_to_one"
)

# Check missing values

assert replay_df[score_columns].notna().all().all(), (
    "Missing scoreboard information"
)

# Verify score differential

home_diff = (
    replay_df["total_home_score"]
    - replay_df["total_away_score"]
)

calculated_diff = home_diff.where(
    replay_df["posteam_type"] == "home",
    -home_diff
)

assert calculated_diff.eq(
    replay_df["score_differential"]
).all(), "Score differential mismatch"

# Save updated dataset

replay_df.to_parquet(
    REPLAY_DATA_PATH,
    index=False
)

print(replay_df.shape)

print(replay_df[[
    "away_team",
    "home_team",
    "total_away_score",
    "total_home_score",
    "score_differential"
]].head(10))

# %% Check Replay Dataset

import pandas as pd
from pathlib import Path

path = Path(REPLAY_DATA_PATH)

replay_check = pd.read_parquet(path)

print("File path:", path.resolve())
print("Shape:", replay_check.shape)
print(replay_check.columns.tolist())

# %% Add Scoreboard Data to Replay Dataset

import nflreadpy as nfl
import pandas as pd

# Load scoreboard data

score_data = nfl.load_pbp(2026).select([
    "game_id",
    "play_id",
    "posteam",
    "home_team",
    "away_team",
    "posteam_score",
    "defteam_score"
]).to_pandas()

# Load existing replay dataset

replay_df = pd.read_parquet(
    REPLAY_DATA_PATH
)

replay_df = replay_df.drop(
    columns=[
        "home_team",
        "away_team",
        "total_home_score",
        "total_away_score",
        "posteam_score",
        "defteam_score"
    ],
    errors="ignore"
)

# Merge datasets

replay_df = replay_df.merge(
    score_data,
    on=["game_id", "play_id", "posteam"],
    how="left",
    validate="one_to_one"
)

# Determine whether the offense is the home team

offense_is_home = (
    replay_df["posteam"] == replay_df["home_team"]
)

# Reconstruct pre-snap scoreboard

replay_df["total_home_score"] = (
    replay_df["posteam_score"].where(
        offense_is_home,
        replay_df["defteam_score"]
    )
)

replay_df["total_away_score"] = (
    replay_df["defteam_score"].where(
        offense_is_home,
        replay_df["posteam_score"]
    )
)

# Verify missing values

score_columns = [
    "home_team",
    "away_team",
    "total_home_score",
    "total_away_score"
]

assert replay_df[score_columns].notna().all().all(), (
    "Missing scoreboard information"
)

# Verify score differential

calculated_diff = (
    replay_df["posteam_score"]
    - replay_df["defteam_score"]
)

mismatches = replay_df[
    calculated_diff != replay_df["score_differential"]
]

print("Score mismatches:", len(mismatches))

if not mismatches.empty:

    print(mismatches[[
        "game_id",
        "play_id",
        "posteam",
        "posteam_score",
        "defteam_score",
        "score_differential"
    ]].head(20))

assert mismatches.empty, "Score differential mismatch"

# Remove temporary columns

replay_df = replay_df.drop(
    columns=["posteam_score", "defteam_score"]
)

# Save updated dataset

replay_df.to_parquet(
    REPLAY_DATA_PATH,
    index=False
)

print("Updated dataset:", replay_df.shape)

print(replay_df[score_columns].head(10))
# %%
