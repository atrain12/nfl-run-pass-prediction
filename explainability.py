# %% Imports

import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from functools import lru_cache
from prediction import load_models


# %% Load SHAP Explainer

@lru_cache(maxsize=1)
def load_explainer():

    _, xgb_bundle = load_models()

    explainer = shap.TreeExplainer(
        xgb_bundle["model"]
    )

    return explainer


# %% Explain Prediction

def explain_prediction(play):

    _, xgb_bundle = load_models()

    X_input = pd.DataFrame([dict(play)])

    X_encoded = xgb_bundle[
        "preprocessor"
    ].transform(X_input)

    X_encoded = X_encoded[
        :, xgb_bundle["feature_mask"]
    ]

    if hasattr(X_encoded, "toarray"):
        X_encoded = X_encoded.toarray()

    X_encoded = X_encoded.astype(np.float32)

    feature_names = xgb_bundle[
        "preprocessor"
    ].get_feature_names_out()

    feature_names = feature_names[
        xgb_bundle["feature_mask"]
    ]

    X_shap = pd.DataFrame(
        X_encoded,
        columns=feature_names
    )

    explainer = load_explainer()

    shap_values = explainer(X_shap)

    return shap_values[0]

# %% Feature Contribution Plot

def plot_feature_contributions(
    explanation,
    max_features=10
):

    feature_names = [
        name.replace("num__", "")
            .replace("cat__", "")
            .replace("_", " ")
            .title()
        for name in explanation.feature_names
    ]

    contributions = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Value": explanation.values
    })

    contributions["Importance"] = (
        contributions["SHAP Value"].abs()
    )

    contributions = contributions.sort_values(
        "Importance",
        ascending=False
    ).head(max_features)

    contributions = contributions.iloc[::-1]

    colors = np.where(
        contributions["SHAP Value"] >= 0,
        "#4169E1",
        "#FFA500"
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    fig.patch.set_facecolor("#101720")
    ax.set_facecolor("#101720")

    ax.barh(
        contributions["Feature"],
        contributions["SHAP Value"],
        color=colors
    )

    ax.axvline(
        0,
        color="white",
        linewidth=0.8
    )

    ax.set_xlabel(
        "SHAP Value (Log-Odds)",
        color="white"
    )

    ax.tick_params(colors="white")

    ax.set_title(
        "Feature Contributions",
        color="white",
        fontsize=15
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.grid(
        axis="x",
        alpha=0.1
    )

    plt.tight_layout()

    return fig