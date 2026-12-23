# %% Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    log_loss,
    brier_score_loss
)
from preprocessing import preprocessor

from preprocessing import (
    X_train_encoded,
    X_val_encoded,
    y_train,
    y_val
)

from config import MODEL_DIR, RF_MODEL_PATH

# %% Baseline Model
dummy_model = DummyClassifier(strategy="most_frequent")

dummy_model.fit(X_train_encoded, y_train)

dummy_preds = dummy_model.predict(X_val_encoded)

dummy_accuracy = accuracy_score(y_val, dummy_preds)

print(f"Baseline Accuracy: {dummy_accuracy:.2%}")

# %% Logistic Regression
lr_model = make_pipeline(
    StandardScaler(with_mean=False),
    LogisticRegression(max_iter=2000)
)

lr_model.fit(X_train_encoded, y_train)

lr_preds = lr_model.predict(X_val_encoded)

lr_accuracy = accuracy_score(y_val, lr_preds)

print(f"Logistic Regression Accuracy: {lr_accuracy:.2%}")

# %% Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_encoded, y_train)

rf_preds = rf_model.predict(X_val_encoded)

rf_accuracy = accuracy_score(y_val, rf_preds)

print(f"Random Forest Accuracy: {rf_accuracy:.2%}")

# %% Model Comparison
results = pd.DataFrame({
    "Model": [
        "Dummy Classifier",
        "Logistic Regression",
        "Random Forest"
    ],
    "Accuracy": [
        dummy_accuracy,
        lr_accuracy,
        rf_accuracy
    ]
})

print(results)

# %% Confusion Matrix
cm = confusion_matrix(
    y_val,
    rf_preds,
    labels=["run", "pass"]
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Run", "Pass"],
    yticklabels=["Run", "Pass"]
)

plt.xlabel("Predicted Play")
plt.ylabel("Actual Play")
plt.title("Random Forest Confusion Matrix")
plt.tight_layout()
plt.show()

# %% Classification Report
print(classification_report(y_val, lr_preds))
print(classification_report(y_val, rf_preds))

# %% Probability Predictions
rf_probs = rf_model.predict_proba(X_val_encoded)

print(rf_model.classes_)
print(rf_probs[:10])

# %% Model Evaluation
models = {
    "Logistic Regression": lr_model,
    "Random Forest": rf_model
}

evaluation_results = []

y_val_binary = (y_val == "pass").astype(int)

for name, model in models.items():

    predictions = model.predict(X_val_encoded)
    probabilities = model.predict_proba(X_val_encoded)

    pass_index = list(model.classes_).index("pass")
    pass_probs = probabilities[:, pass_index]

    evaluation_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "ROC-AUC": roc_auc_score(y_val_binary, pass_probs),
        "Log Loss": log_loss(y_val, probabilities,
                             labels=model.classes_),
        "Brier Score": brier_score_loss(y_val_binary, pass_probs)
    })

evaluation_df = pd.DataFrame(evaluation_results)

print(evaluation_df)

# %% Adjust Classification Thresholds
pass_index = list(rf_model.classes_).index("pass")
rf_pass_probs = rf_probs[:, pass_index]

thresholds = [0.50, 0.55, 0.60, 0.65, 0.70]

for threshold in thresholds:

    rf_preds_adjusted = np.where(
        rf_pass_probs >= threshold,
        "pass",
        "run"
    )

    print(f"\nClassification Threshold: {threshold:.2f}")
    print(classification_report(y_val, rf_preds_adjusted))
    print("-" * 60)

# %% Overfitting Analysis
threshold = 0.55

pass_index = list(rf_model.classes_).index("pass")

train_pass_probs = rf_model.predict_proba(
    X_train_encoded
)[:, pass_index]

val_pass_probs = rf_model.predict_proba(
    X_val_encoded
)[:, pass_index]

train_preds = np.where(
    train_pass_probs >= threshold, "pass", "run"
)

val_preds = np.where(
    val_pass_probs >= threshold, "pass", "run"
)

train_accuracy = accuracy_score(y_train, train_preds)
val_accuracy = accuracy_score(y_val, val_preds)

print(f"Training Accuracy: {train_accuracy:.2%}")
print(f"Validation Accuracy: {val_accuracy:.2%}")
print(f"Accuracy Gap: {(train_accuracy - val_accuracy)*100:.2f} pp")

# %% Feature Importance
feature_names = preprocessor.get_feature_names_out()

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance.head(15))

plt.figure(figsize=(10, 7))

sns.barplot(
    data=feature_importance.head(15),
    x="Importance",
    y="Feature",
    color="royalblue"
)

plt.title("Random Forest – Top 15 Feature Importances")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# %% Hyperparameter Optimization
from sklearn.model_selection import ParameterGrid

param_grid = {
    "n_estimators": [100],
    "max_depth": [5, 10, 15, 20],
    "min_samples_leaf": [1, 5, 15],
    "max_features": ["sqrt", 0.5]
}

parameter_combinations = list(ParameterGrid(param_grid))

print(f"Number of combinations: {len(parameter_combinations)}")

# %% Hyperparameter Search
tuning_results = []

for i, params in enumerate(parameter_combinations):

    print(f"Training model {i+1}/{len(parameter_combinations)}")

    model = RandomForestClassifier(
        **params,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train_encoded, y_train)

    probabilities = model.predict_proba(X_val_encoded)

    pass_index = list(model.classes_).index("pass")
    pass_probs = probabilities[:, pass_index]

    predictions = model.predict(X_val_encoded)

    tuning_results.append({
        **params,
        "Accuracy": accuracy_score(y_val, predictions),
        "Log Loss": log_loss(
            y_val, probabilities, labels=model.classes_
        ),
        "ROC-AUC": roc_auc_score(
            (y_val == "pass").astype(int), pass_probs
        ),
        "Brier Score": brier_score_loss(
            (y_val == "pass").astype(int), pass_probs
        )
    })

# %% Hyperparameter Results
tuning_df = pd.DataFrame(tuning_results)

tuning_df = tuning_df.sort_values(
    by="Log Loss",
    ascending=True
)

print(tuning_df.head(10).to_string(index=False))

# %% Advanced Random Forest
rf_advanced = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_leaf=5,
    max_features=0.5,
    random_state=42,
    n_jobs=-1
)

rf_advanced.fit(X_train_encoded, y_train)

rf_advanced_preds = rf_advanced.predict(X_val_encoded)
rf_advanced_probs = rf_advanced.predict_proba(X_val_encoded)

# %% Advanced Model Evaluation
pass_index = list(rf_advanced.classes_).index("pass")
pass_probs = rf_advanced_probs[:, pass_index]

y_val_binary = (y_val == "pass").astype(int)

print(f"Accuracy: {accuracy_score(y_val, rf_advanced_preds):.6f}")
print(f"Log Loss: {log_loss(y_val, rf_advanced_probs):.6f}")
print(f"ROC-AUC: {roc_auc_score(y_val_binary, pass_probs):.6f}")
print(f"Brier Score: {brier_score_loss(y_val_binary, pass_probs):.6f}")

print(classification_report(y_val, rf_advanced_preds))

# %% Advanced Feature Importance
feature_importance_advanced = pd.DataFrame({
    "Feature": preprocessor.get_feature_names_out(),
    "Importance": rf_advanced.feature_importances_
})

feature_importance_advanced = (
    feature_importance_advanced.sort_values(
        by="Importance",
        ascending=False
    )
)

plt.figure(figsize=(10, 8))

sns.barplot(
    data=feature_importance_advanced.head(20),
    x="Importance",
    y="Feature",
    color="royalblue"
)

plt.title("Advanced Random Forest – Feature Importance")
plt.tight_layout()
plt.show()

# %% Multi-Season Random Forest
rf_multiseason = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_leaf=5,
    max_features=0.5,
    random_state=42,
    n_jobs=-1
)

rf_multiseason.fit(X_train_encoded, y_train)

rf_multiseason_preds = rf_multiseason.predict(X_val_encoded)
rf_multiseason_probs = rf_multiseason.predict_proba(X_val_encoded)

# %% Multi-Season Model Evaluation
pass_index = list(rf_multiseason.classes_).index("pass")
pass_probs = rf_multiseason_probs[:, pass_index]

y_val_binary = (y_val == "pass").astype(int)

print(f"Training Accuracy: {rf_multiseason.score(X_train_encoded, y_train):.6f}")

print(f"Accuracy: {accuracy_score(y_val, rf_multiseason_preds):.6f}")
print(f"Log Loss: {log_loss(y_val, rf_multiseason_probs):.6f}")
print(f"ROC-AUC: {roc_auc_score(y_val_binary, pass_probs):.6f}")
print(f"Brier Score: {brier_score_loss(y_val_binary, pass_probs):.6f}")

print(classification_report(y_val, rf_multiseason_preds))

#%% Feature Importance for Multi-Season Model
feature_importance_multiseason = pd.DataFrame({
    "Feature": preprocessor.get_feature_names_out(),
    "Importance": rf_multiseason.feature_importances_
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(10, 8))

sns.barplot(
    data=feature_importance_multiseason.head(20),
    x="Importance",
    y="Feature",
    color="royalblue"
)

plt.title("Multi-Season Random Forest – Feature Importance")
plt.tight_layout()
plt.show()

# %% Check Imported Features

print("Training shape:", X_train_encoded.shape)
print("Validation shape:", X_val_encoded.shape)

print("Model features:", rf_multiseason.n_features_in_)

print(preprocessor.get_feature_names_out())

# %% Final RF Feature Selection

excluded_features = [
    "num__offense_pass_rate_last_5",
    "num__defense_pass_rate_last_5",
    "num__offense_situational_pass_rate",
    "num__defense_situational_pass_rate"
]

feature_names = preprocessor.get_feature_names_out()

feature_mask = ~np.isin(feature_names, excluded_features)

X_train_rf = X_train_encoded[:, feature_mask]
X_val_rf = X_val_encoded[:, feature_mask]

rf_feature_names = feature_names[feature_mask]

print(X_train_rf.shape)
print(X_val_rf.shape)

# %% Final RF Hyperparameter Grid

from sklearn.model_selection import ParameterGrid

param_grid = {
    "n_estimators": [100],
    "max_depth": [8, 10, 15],
    "min_samples_leaf": [5, 15],
    "max_features": [0.5, 0.75]
}

parameter_combinations = list(ParameterGrid(param_grid))

print(f"Number of combinations: {len(parameter_combinations)}")

# %% Final RF Hyperparameter Search

tuning_results = []

best_log_loss = np.inf
best_rf = None
best_params = None

y_val_binary = (y_val == "pass").astype(int)

for i, params in enumerate(parameter_combinations):

    print(f"Training model {i+1}/{len(parameter_combinations)}")

    model = RandomForestClassifier(
        **params,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train_rf, y_train)

    predictions = model.predict(X_val_rf)
    probabilities = model.predict_proba(X_val_rf)

    pass_index = list(model.classes_).index("pass")
    pass_probs = probabilities[:, pass_index]

    current_log_loss = log_loss(
        y_val, probabilities, labels=model.classes_
    )

    tuning_results.append({
        **params,
        "Training Accuracy": model.score(X_train_rf, y_train),
        "Accuracy": accuracy_score(y_val, predictions),
        "Log Loss": current_log_loss,
        "ROC-AUC": roc_auc_score(y_val_binary, pass_probs),
        "Brier Score": brier_score_loss(y_val_binary, pass_probs)
    })

    if current_log_loss < best_log_loss:

        best_log_loss = current_log_loss
        best_rf = model
        best_params = params.copy()

# %% Final RF Tuning Results

tuning_df = pd.DataFrame(tuning_results)

tuning_df = tuning_df.sort_values(
    by="Log Loss",
    ascending=True
)

print(tuning_df.to_string(index=False))

print("\nBest parameters:")
print(best_params)

print(f"\nBest Log Loss: {best_log_loss:.6f}")

# %% Random Forest Tree Count Optimization

tree_counts = [100, 200, 300, 500]

tree_results = []

rf_params = best_params.copy()
rf_params.pop("n_estimators")

rf_tree_search = RandomForestClassifier(
    **rf_params,
    n_estimators=100,
    warm_start=True,
    random_state=42,
    n_jobs=-1
)

for n_trees in tree_counts:

    print(f"Training Random Forest with {n_trees} trees...")

    rf_tree_search.set_params(n_estimators=n_trees)

    rf_tree_search.fit(X_train_rf, y_train)

    predictions = rf_tree_search.predict(X_val_rf)
    probabilities = rf_tree_search.predict_proba(X_val_rf)

    pass_index = list(rf_tree_search.classes_).index("pass")
    pass_probs = probabilities[:, pass_index]

    tree_results.append({
        "Trees": n_trees,
        "Training Accuracy": rf_tree_search.score(
            X_train_rf, y_train
        ),
        "Accuracy": accuracy_score(y_val, predictions),
        "Log Loss": log_loss(y_val, probabilities),
        "ROC-AUC": roc_auc_score(y_val_binary, pass_probs),
        "Brier Score": brier_score_loss(y_val_binary, pass_probs)
    })

tree_df = pd.DataFrame(tree_results)

print(tree_df.to_string(index=False))

# %% Tree Count Analysis

plt.figure(figsize=(8, 5))

plt.plot(
    tree_df["Trees"],
    tree_df["Log Loss"],
    marker="o"
)

plt.xlabel("Number of Trees")
plt.ylabel("Validation Log Loss")
plt.title("Random Forest – Number of Trees")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# %% Final Random Forest
rf_final = rf_tree_search

print(rf_final.get_params())

# %% Save Final Random Forest
import joblib
from pathlib import Path

MODEL_DIR.mkdir(exist_ok=True)

joblib.dump(
    {
        "model": rf_final,
        "preprocessor": preprocessor,
        "feature_mask": feature_mask,
        "feature_names": rf_feature_names
    },
    RF_MODEL_PATH,
    compress=3
)

print("Random Forest saved successfully.")

