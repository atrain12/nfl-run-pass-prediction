# %% Imports

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from xgboost import XGBClassifier
from scipy.sparse import issparse

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
    roc_auc_score,
    brier_score_loss
)

from preprocessing import (
    X_train_encoded,
    X_val_encoded,
    y_train,
    y_val,
    preprocessor
)

from config import MODEL_DIR, XGB_MODEL_PATH

# %% Feature Selection

excluded_features = [
    "num__offense_pass_rate_last_5",
    "num__defense_pass_rate_last_5",
    "num__offense_situational_pass_rate",
    "num__defense_situational_pass_rate"
]

feature_names = preprocessor.get_feature_names_out()

feature_mask = ~np.isin(feature_names, excluded_features)

X_train_xgb = X_train_encoded[:, feature_mask]
X_val_xgb = X_val_encoded[:, feature_mask]

xgb_feature_names = feature_names[feature_mask]

# %% Data Conversion

X_train_xgb = (
    X_train_xgb.toarray()
    if issparse(X_train_xgb)
    else X_train_xgb
).astype(np.float32)

X_val_xgb = (
    X_val_xgb.toarray()
    if issparse(X_val_xgb)
    else X_val_xgb
).astype(np.float32)

y_train_binary = (y_train == "pass").astype(int)
y_val_binary = (y_val == "pass").astype(int)

print("Training:", X_train_xgb.shape)
print("Validation:", X_val_xgb.shape)

# %% Initial XGBoost Model

xgb_model = XGBClassifier(
    n_estimators=1000,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    early_stopping_rounds=30,
    tree_method="hist",
    random_state=42,
    n_jobs=-1
)

xgb_model.fit(
    X_train_xgb,
    y_train_binary,
    eval_set=[(X_val_xgb, y_val_binary)],
    verbose=50
)

print(f"Best number of trees: {xgb_model.best_iteration + 1}")

# %% Learning Curve

history = xgb_model.evals_result()
val_loss = history["validation_0"]["logloss"]

plt.figure(figsize=(10, 5))

plt.plot(val_loss, label="Validation Log Loss")

plt.axvline(
    x=xgb_model.best_iteration,
    color="red",
    linestyle="--",
    label="Best Iteration"
)

plt.xlabel("Boosting Iteration")
plt.ylabel("Log Loss")
plt.title("XGBoost Learning Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# %% XGBoost Evaluation

xgb_predictions = xgb_model.predict(X_val_xgb)
xgb_probs = xgb_model.predict_proba(X_val_xgb)[:, 1]

print(f"Training Accuracy: {xgb_model.score(X_train_xgb, y_train_binary):.6f}")
print(f"Accuracy: {accuracy_score(y_val_binary, xgb_predictions):.6f}")
print(f"Log Loss: {log_loss(y_val_binary, xgb_probs):.6f}")
print(f"ROC-AUC: {roc_auc_score(y_val_binary, xgb_probs):.6f}")
print(f"Brier Score: {brier_score_loss(y_val_binary, xgb_probs):.6f}")

print(classification_report(
    y_val_binary,
    xgb_predictions,
    labels=[0, 1],
    target_names=["run", "pass"]
))

# %% XGBoost Hyperparameter Grid

from sklearn.model_selection import ParameterGrid

xgb_param_grid = {
    "max_depth": [3, 4, 6],
    "learning_rate": [0.03, 0.05],
    "min_child_weight": [1, 5]
}

xgb_combinations = list(ParameterGrid(xgb_param_grid))

print(f"Number of combinations: {len(xgb_combinations)}")

# %% XGBoost Hyperparameter Search

xgb_tuning_results = []

best_xgb_log_loss = np.inf
best_xgb = None
best_xgb_params = None

for i, params in enumerate(xgb_combinations):

    print(f"\nTraining model {i+1}/{len(xgb_combinations)}")
    print(params)

    model = XGBClassifier(
        **params,
        n_estimators=1500,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        early_stopping_rounds=40,
        tree_method="hist",
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train_xgb,
        y_train_binary,
        eval_set=[(X_val_xgb, y_val_binary)],
        verbose=False
    )

    predictions = model.predict(X_val_xgb)
    probabilities = model.predict_proba(X_val_xgb)[:, 1]

    current_log_loss = log_loss(
        y_val_binary, probabilities
    )

    xgb_tuning_results.append({
        **params,
        "Trees": model.best_iteration + 1,
        "Training Accuracy": model.score(
            X_train_xgb, y_train_binary
        ),
        "Accuracy": accuracy_score(
            y_val_binary, predictions
        ),
        "Log Loss": current_log_loss,
        "ROC-AUC": roc_auc_score(
            y_val_binary, probabilities
        ),
        "Brier Score": brier_score_loss(
            y_val_binary, probabilities
        )
    })

    print(f"Log Loss: {current_log_loss:.6f}")

    if current_log_loss < best_xgb_log_loss:

        best_xgb_log_loss = current_log_loss
        best_xgb = model
        best_xgb_params = params.copy()

        # %% XGBoost Tuning Results

xgb_tuning_df = pd.DataFrame(xgb_tuning_results)

xgb_tuning_df = xgb_tuning_df.sort_values(
    by="Log Loss",
    ascending=True
)

print(xgb_tuning_df.to_string(index=False))

print("\nBest parameters:")
print(best_xgb_params)

print(f"\nBest Log Loss: {best_xgb_log_loss:.6f}")
print(f"Best number of trees: {best_xgb.best_iteration + 1}")

# %% XGBoost Feature Importance

xgb_feature_importance = pd.DataFrame({
    "Feature": xgb_feature_names,
    "Importance": best_xgb.feature_importances_
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(10, 8))

sns.barplot(
    data=xgb_feature_importance.head(20),
    x="Importance",
    y="Feature",
    color="royalblue"
)

plt.title("XGBoost – Feature Importance")
plt.tight_layout()
plt.show()

# %% XGBoost Feature Set Comparison

all_feature_names = preprocessor.get_feature_names_out()

historical_columns = [
    "num__offense_pass_rate_last_5",
    "num__defense_pass_rate_last_5"
]

situational_columns = [
    "num__offense_situational_pass_rate",
    "num__defense_situational_pass_rate"
]

feature_sets = {
    "82 Features": ~np.isin(
        all_feature_names,
        historical_columns + situational_columns
    ),

    "84 Features": ~np.isin(
        all_feature_names,
        situational_columns
    ),

    "86 Features": np.ones(
        len(all_feature_names), dtype=bool
    )
}

# %% XGBoost Feature Set Training

from sklearn.base import clone

xgb_feature_results = []
xgb_feature_models = {}

for name, mask in feature_sets.items():

    print(f"\nEvaluating {name}...")

    X_train_current = X_train_encoded[:, mask]
    X_val_current = X_val_encoded[:, mask]

    if issparse(X_train_current):
        X_train_current = X_train_current.toarray()

    if issparse(X_val_current):
        X_val_current = X_val_current.toarray()

    X_train_current = X_train_current.astype(np.float32)
    X_val_current = X_val_current.astype(np.float32)

    if name == "82 Features":

        # Already trained during hyperparameter search
        model = best_xgb

    else:

        # Copy hyperparameters without trained trees
        model = clone(best_xgb)

        model.fit(
            X_train_current,
            y_train_binary,
            eval_set=[
                (X_val_current, y_val_binary)
            ],
            verbose=False
        )

    predictions = model.predict(X_val_current)
    probabilities = model.predict_proba(X_val_current)[:, 1]

    xgb_feature_models[name] = model

    xgb_feature_results.append({
        "Feature Set": name,
        "Trees": model.best_iteration + 1,
        "Training Accuracy": model.score(
            X_train_current, y_train_binary
        ),
        "Accuracy": accuracy_score(
            y_val_binary, predictions
        ),
        "Log Loss": log_loss(
            y_val_binary, probabilities
        ),
        "ROC-AUC": roc_auc_score(
            y_val_binary, probabilities
        ),
        "Brier Score": brier_score_loss(
            y_val_binary, probabilities
        )
    })

# %% XGBoost Feature Set Results

xgb_feature_df = pd.DataFrame(xgb_feature_results)

xgb_feature_df = xgb_feature_df.sort_values(
    by="Log Loss",
    ascending=True
)

print(xgb_feature_df.to_string(index=False))

# %% Save Final XGBoost Model

import joblib
from pathlib import Path

xgb_final = xgb_feature_models["86 Features"]

XGB_MODEL_PATH.mkdir(exist_ok=True)

joblib.dump({
    "model": xgb_final,
    "preprocessor": preprocessor,
    "feature_mask": feature_sets["86 Features"],
    "feature_names": all_feature_names
}, "XGB_MODEL_PATH")

print("XGBoost model saved successfully.")

# %%
