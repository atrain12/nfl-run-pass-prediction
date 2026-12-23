# %% Imports

import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from functools import lru_cache

# %% Load Models

from config import RF_MODEL_PATH, XGB_MODEL_PATH


@lru_cache(maxsize=1)
def load_models():

    rf_bundle = joblib.load(
        RF_MODEL_PATH
    )

    xgb_bundle = joblib.load(
        XGB_MODEL_PATH
    )

    return rf_bundle, xgb_bundle


# %% Prediction Function

def predict_run_pass(play):

    rf_bundle, xgb_bundle = load_models()

    X_input = pd.DataFrame([dict(play)])

    # Random Forest
    rf_X = rf_bundle["preprocessor"].transform(
        X_input
    )

    rf_X = rf_X[:, rf_bundle["feature_mask"]]

    rf_model = rf_bundle["model"]

    pass_index = list(rf_model.classes_).index("pass")

    rf_probability = rf_model.predict_proba(
        rf_X
    )[0, pass_index]

    # XGBoost
    xgb_X = xgb_bundle["preprocessor"].transform(
        X_input
    )

    xgb_X = xgb_X[:, xgb_bundle["feature_mask"]]

    if hasattr(xgb_X, "toarray"):
        xgb_X = xgb_X.toarray()

    xgb_X = xgb_X.astype(np.float32)

    xgb_probability = (
        xgb_bundle["model"].predict_proba(xgb_X)[0, 1]
    )

    # Ensemble
    pass_probability = (
        rf_probability + xgb_probability
    ) / 2

    run_probability = 1 - pass_probability

    predicted_play = (
        "pass" if pass_probability >= 0.5 else "run"
    )

    return {
        "prediction": predicted_play,
        "pass_probability": float(pass_probability),
        "run_probability": float(run_probability),
        "confidence": float(
            max(pass_probability, run_probability)
        ),
        "rf_probability": float(rf_probability),
        "xgb_probability": float(xgb_probability)
    }