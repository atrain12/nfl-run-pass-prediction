# %% Imports

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    log_loss,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
    classification_report
)

from sklearn.calibration import calibration_curve

from replay import (
    load_replay_data,
    calculate_game_predictions
)


# %% Prepare Evaluation Data

@st.cache_data
def prepare_evaluation_data():

    df = load_replay_data().copy()

    df["pass_probability"] = (
        calculate_game_predictions(df)
    )

    df["predicted"] = np.where(
        df["pass_probability"] >= 0.5,
        "pass",
        "run"
    )

    df["actual_pass"] = (
        df["actual_play"] == "pass"
    ).astype(int)

    df["correct"] = (
        df["predicted"] == df["actual_play"]
    )

    df["confidence"] = np.maximum(
        df["pass_probability"],
        1 - df["pass_probability"]
    )

    return df

# %% Performance Dashboard

def render_performance():

    st.title("Model Performance")

    st.caption(
        "Independent out-of-sample evaluation "
        "on the 2026 NFL season."
    )

    with st.spinner("Calculating model performance..."):

        df = prepare_evaluation_data()

    y = df["actual_pass"]

    probabilities = df["pass_probability"]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    accuracy = accuracy_score(y, predictions)

    loss = log_loss(y, probabilities)

    auc = roc_auc_score(y, probabilities)

    brier = brier_score_loss(
        y, probabilities
    )

    baseline = y.mean()

    # Key metrics

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy:.2%}")
    col2.metric("ROC-AUC", f"{auc:.4f}")
    col3.metric("Log Loss", f"{loss:.4f}")
    col4.metric("Brier Score", f"{brier:.4f}")

    col1, col2, col3 = st.columns(3)

    col1.metric("Test Plays", f"{len(df):,}")

    col2.metric(
        "NFL Games",
        df["game_id"].nunique()
    )

    col3.metric(
        "Improvement over Baseline",
        f"{(accuracy - baseline) * 100:.2f} pp"
    )

    st.divider()

    # Navigation tabs

    tab1, tab2, tab3, tab4 = st.tabs([
        "Model Comparison",
        "Classification",
        "Situational Analysis",
        "Calibration"
    ])

    with tab1:
        render_model_comparison()

    with tab2:
        render_classification(df)

    with tab3:
        render_situational_analysis(df)

    with tab4:
        render_calibration(df)

# %% Model Comparison

def render_model_comparison():

    st.subheader("Model Comparison")

    results = pd.DataFrame({
        "Model": [
            "RF + XGBoost",
            "RF + XGB + NN",
            "XGBoost",
            "Random Forest",
            "Neural Network"
        ],
        "Accuracy": [
            0.728130,
            0.726736,
            0.725415,
            0.722884,
            0.717419
        ],
        "Log Loss": [
            0.513643,
            0.514009,
            0.514661,
            0.517489,
            0.528577
        ],
        "ROC-AUC": [
            0.808332,
            0.808521,
            0.807097,
            0.804832,
            0.794581
        ],
        "Brier Score": [
            0.173736,
            0.173788,
            0.174150,
            0.175237,
            0.179352
        ]
    })

    st.dataframe(
        results.round(4),
        hide_index=True
    )

    st.caption(
        "Results from the original frozen-model "
        "test evaluation."
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.barh(
        results["Model"],
        results["Accuracy"] * 100,
        color=[
            "seagreen",
            "royalblue",
            "royalblue",
            "royalblue",
            "royalblue"
        ]
    )

    ax.axvline(
        59.9127,
        color="black",
        linestyle="--",
        label="Majority Baseline"
    )

    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("2026 Test Dataset")
    ax.legend()

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

# %% Classification

def render_classification(df):

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        df["actual_play"],
        df["predicted"],
        labels=["run", "pass"]
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Run", "Pass"],
        yticklabels=["Run", "Pass"],
        ax=ax
    )

    ax.set_xlabel("Predicted Play")
    ax.set_ylabel("Actual Play")
    ax.set_title("RF + XGBoost Ensemble")

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification Report")

    report = classification_report(
        df["actual_play"],
        df["predicted"],
        output_dict=True
    )

    report_df = pd.DataFrame(
        report
    ).transpose()

    st.dataframe(report_df.round(3))

# %% Situational Analysis

def render_situational_analysis(df):

    st.subheader("Accuracy by Down and Distance")

    df = df.copy()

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

    accuracy_table = pd.crosstab(
        df["down"],
        df["distance_category"],
        values=df["correct"],
        aggfunc="mean"
    ) * 100

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.heatmap(
        accuracy_table,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Accuracy (%)"}
    )

    ax.set_title("Situational Prediction Accuracy")
    ax.set_xlabel("Distance Category")
    ax.set_ylabel("Down")

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Sample Sizes")

    counts = pd.crosstab(
        df["down"],
        df["distance_category"]
    )

    st.dataframe(counts)

# %% Calibration

def render_calibration(df):

    st.subheader("Probability Calibration")

    actual, predicted = calibration_curve(
        df["actual_pass"],
        df["pass_probability"],
        n_bins=10,
        strategy="quantile"
    )

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.plot(
        predicted,
        actual,
        marker="o",
        color="royalblue",
        label="RF + XGBoost"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        "k--",
        label="Perfect Calibration"
    )

    ax.set_xlabel("Predicted Pass Probability")
    ax.set_ylabel("Actual Pass Frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # Confidence Analysis

    st.subheader("Accuracy by Confidence")

    df = df.copy()

    df["confidence_category"] = pd.cut(
        df["confidence"],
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

    confidence_results = df.groupby(
        "confidence_category",
        observed=True
    ).agg(
        Accuracy=("correct", "mean"),
        Confidence=("confidence", "mean"),
        Plays=("correct", "size")
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    confidence_results[
        ["Accuracy", "Confidence"]
    ].mul(100).plot(
        kind="bar",
        color=["royalblue", "orange"],
        ax=ax
    )

    ax.set_ylim(0, 105)
    ax.set_ylabel("Percentage (%)")
    ax.set_xlabel("Prediction Confidence")
    ax.set_title("Accuracy vs. Confidence")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(
        confidence_results.round(4)
    )