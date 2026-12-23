# %% Imports

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from scipy.sparse import issparse

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    log_loss,
    roc_auc_score,
    brier_score_loss
)

from preprocessing import (
    X_train_encoded,
    X_val_encoded,
    y_train,
    y_val,
    numerical_features,
    preprocessor
)

from config import (
    MODEL_DIR,
    NN_MODEL_PATH,
    NN_PREPROCESSOR_PATH,
    RF_MODEL_PATH,
    XGB_MODEL_PATH
)

torch.manual_seed(42)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print(f"Using device: {device}")

# %% Data Preparation

X_train_nn = (
    X_train_encoded.toarray()
    if issparse(X_train_encoded)
    else X_train_encoded
).astype(np.float32)

X_val_nn = (
    X_val_encoded.toarray()
    if issparse(X_val_encoded)
    else X_val_encoded
).astype(np.float32)

n_numerical = len(numerical_features)

scaler = StandardScaler()

X_train_nn[:, :n_numerical] = scaler.fit_transform(
    X_train_nn[:, :n_numerical]
)

X_val_nn[:, :n_numerical] = scaler.transform(
    X_val_nn[:, :n_numerical]
)

y_train_nn = (y_train == "pass").to_numpy(
    dtype=np.float32
)

y_val_nn = (y_val == "pass").to_numpy(
    dtype=np.float32
)

print(X_train_nn.shape)
print(X_val_nn.shape)

# %% Tensors and DataLoader

X_train_tensor = torch.tensor(X_train_nn)
y_train_tensor = torch.tensor(y_train_nn).reshape(-1, 1)

X_val_tensor = torch.tensor(X_val_nn).to(device)
y_val_tensor = torch.tensor(y_val_nn).reshape(-1, 1).to(device)

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=512,
    shuffle=True
)

print(f"Training samples: {len(train_dataset)}")
print(f"Batches per epoch: {len(train_loader)}")

# %% Neural Network Architecture

class RunPassNetwork(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):

        return self.network(x)


model_nn = RunPassNetwork(
    input_size=X_train_nn.shape[1]
).to(device)

print(model_nn)

print(
    f"Trainable parameters: "
    f"{sum(p.numel() for p in model_nn.parameters() if p.requires_grad)}"
)

# %% Loss Function and Optimizer

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.AdamW(
    model_nn.parameters(),
    lr=0.001,
    weight_decay=0.0001
)

epochs = 60
patience = 8

# %% Neural Network Training

train_losses = []
val_losses = []

best_val_loss = np.inf
best_model_state = None
best_epoch = 0

epochs_without_improvement = 0

for epoch in range(epochs):

    # Training mode
    model_nn.train()

    running_loss = 0.0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        # Reset gradients
        optimizer.zero_grad()

        # Forward pass
        logits = model_nn(X_batch)

        # Calculate loss
        loss = criterion(logits, y_batch)

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        running_loss += loss.item() * X_batch.size(0)

    train_loss = running_loss / len(train_dataset)

    # Validation mode
    model_nn.eval()

    with torch.no_grad():

        val_logits = model_nn(X_val_tensor)

        val_loss = criterion(
            val_logits,
            y_val_tensor
        ).item()

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print(
        f"Epoch {epoch+1:02d}/{epochs} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Val Loss: {val_loss:.6f}"
    )

    # Early Stopping
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_epoch = epoch + 1

        best_model_state = {
            k: v.detach().cpu().clone()
            for k, v in model_nn.state_dict().items()
        }

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:

        print("Early stopping triggered.")
        break

# Restore best model
model_nn.load_state_dict(best_model_state)
model_nn.eval()

print(f"\nBest epoch: {best_epoch}")
print(f"Best Validation Loss: {best_val_loss:.6f}")

# %% Learning Curve

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, len(train_losses) + 1),
    train_losses,
    label="Training Loss"
)

plt.plot(
    range(1, len(val_losses) + 1),
    val_losses,
    label="Validation Loss"
)

plt.axvline(
    x=best_epoch,
    color="red",
    linestyle="--",
    label="Best Epoch"
)

plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("Neural Network Learning Curve")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# %% Neural Network Evaluation

model_nn.eval()

with torch.no_grad():

    val_logits = model_nn(X_val_tensor)

    nn_probs = torch.sigmoid(val_logits)

    nn_probs = nn_probs.cpu().numpy().ravel()

nn_predictions = (nn_probs >= 0.5).astype(int)

print(f"Accuracy: {accuracy_score(y_val_nn, nn_predictions):.6f}")

print(f"Log Loss: {log_loss(y_val_nn, nn_probs):.6f}")

print(f"ROC-AUC: {roc_auc_score(y_val_nn, nn_probs):.6f}")

print(f"Brier Score: {brier_score_loss(y_val_nn, nn_probs):.6f}")

print(classification_report(
    y_val_nn,
    nn_predictions,
    labels=[0, 1],
    target_names=["run", "pass"]
))

# %% Flexible Neural Network

class TunableRunPassNetwork(nn.Module):

    def __init__(self, input_size, hidden_layers, dropout):

        super().__init__()

        layers = []
        previous_size = input_size

        for hidden_size in hidden_layers:

            layers.append(
                nn.Linear(previous_size, hidden_size)
            )

            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

            previous_size = hidden_size

        layers.append(nn.Linear(previous_size, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):

        return self.network(x)

# %% Training Function

def train_network(hidden_layers, dropout):

    torch.manual_seed(42)

    model = TunableRunPassNetwork(
        input_size=X_train_nn.shape[1],
        hidden_layers=hidden_layers,
        dropout=dropout
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001
    )

    best_loss = np.inf
    best_state = None
    best_epoch = 0

    no_improvement = 0

    for epoch in range(60):

        model.train()

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            logits = model(X_batch)

            loss = criterion(logits, y_batch)

            loss.backward()
            optimizer.step()

        model.eval()

        with torch.no_grad():

            val_logits = model(X_val_tensor)

            val_loss = criterion(
                val_logits, y_val_tensor
            ).item()

        if val_loss < best_loss:

            best_loss = val_loss
            best_epoch = epoch + 1

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            no_improvement = 0

        else:

            no_improvement += 1

        if no_improvement >= 8:
            break

    model.load_state_dict(best_state)
    model.eval()

    return model, best_epoch, best_loss

# %% Neural Network Hyperparameter Search

from itertools import product

architectures = [
    [32, 16],
    [64, 32],
    [128, 64, 32]
]

dropout_rates = [0.15, 0.35]

nn_combinations = list(
    product(architectures, dropout_rates)
)

nn_tuning_results = []

best_nn = None
best_nn_loss = np.inf
best_nn_params = None

for i, (architecture, dropout) in enumerate(nn_combinations):

    print(f"\nTraining model {i+1}/{len(nn_combinations)}")
    print(f"Architecture: {architecture}")
    print(f"Dropout: {dropout}")

    model, best_epoch, val_loss = train_network(
        architecture,
        dropout
    )

    with torch.no_grad():

        probabilities = torch.sigmoid(
            model(X_val_tensor)
        ).cpu().numpy().ravel()

    predictions = (probabilities >= 0.5).astype(int)

    nn_tuning_results.append({
        "Architecture": str(architecture),
        "Dropout": dropout,
        "Parameters": sum(
            p.numel() for p in model.parameters()
        ),
        "Best Epoch": best_epoch,
        "Accuracy": accuracy_score(
            y_val_nn, predictions
        ),
        "Log Loss": log_loss(
            y_val_nn, probabilities
        ),
        "ROC-AUC": roc_auc_score(
            y_val_nn, probabilities
        ),
        "Brier Score": brier_score_loss(
            y_val_nn, probabilities
        )
    })

    print(f"Best epoch: {best_epoch}")
    print(f"Validation Loss: {val_loss:.6f}")

    if val_loss < best_nn_loss:

        best_nn_loss = val_loss
        best_nn = model

        best_nn_params = {
            "hidden_layers": architecture,
            "dropout": dropout
        }

# %% Neural Network Tuning Results

nn_tuning_df = pd.DataFrame(nn_tuning_results)

nn_tuning_df = nn_tuning_df.sort_values(
    by="Log Loss",
    ascending=True
)

print(nn_tuning_df.to_string(index=False))

print("\nBest configuration:")
print(best_nn_params)

print(f"Best Log Loss: {best_nn_loss:.6f}")

# %% Save Final Neural Network

import joblib
from pathlib import Path

MODEL_DIR.mkdir(exist_ok=True)

torch.save(
    {
        "model_state_dict": {
            k: v.detach().cpu()
            for k, v in model_nn.state_dict().items()
        },
        "input_size": X_train_nn.shape[1],
        "hidden_layers": [128, 64, 32],
        "dropout": 0.15
    },
    "NN_MODEL_PATH"
)

joblib.dump({
    "preprocessor": preprocessor,
    "scaler": scaler,
    "n_numerical": n_numerical
}, "NN_PREPROCESSOR_PATH")

print("Neural Network saved successfully.")

# %% Probability Calibration Preparation

from sklearn.calibration import calibration_curve
from preprocessing import X_val

rf_bundle = joblib.load(
    "RF_MODEL_PATH"
)

xgb_bundle = joblib.load(
    "XGB_MODEL_PATH"
)

# Random Forest probabilities
rf_X = rf_bundle["preprocessor"].transform(X_val)
rf_X = rf_X[:, rf_bundle["feature_mask"]]

rf_probability = rf_bundle["model"].predict_proba(
    rf_X
)

rf_pass_index = list(
    rf_bundle["model"].classes_
).index("pass")

rf_probability = rf_probability[:, rf_pass_index]


# XGBoost probabilities
xgb_X = xgb_bundle["preprocessor"].transform(X_val)
xgb_X = xgb_X[:, xgb_bundle["feature_mask"]]

if issparse(xgb_X):
    xgb_X = xgb_X.toarray()

xgb_X = xgb_X.astype(np.float32)

xgb_probability = xgb_bundle["model"].predict_proba(
    xgb_X
)[:, 1]


# Neural Network probabilities
model_nn.eval()

with torch.no_grad():

    nn_probability = torch.sigmoid(
        model_nn(X_val_tensor)
    ).cpu().numpy().ravel()


model_probabilities = {
    "Random Forest": rf_probability,
    "XGBoost": xgb_probability,
    "Neural Network": nn_probability
}

# %% Calibration Curve Comparison

plt.figure(figsize=(8, 8))

for name, probabilities in model_probabilities.items():

    actual_frequency, predicted_probability = calibration_curve(
        y_val_nn,
        probabilities,
        n_bins=10,
        strategy="quantile"
    )

    plt.plot(
        predicted_probability,
        actual_frequency,
        marker="o",
        label=name
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="black",
    label="Perfect Calibration"
)

plt.xlabel("Predicted Pass Probability")
plt.ylabel("Actual Pass Frequency")
plt.title("Model Calibration Comparison")

plt.xlim(0, 1)
plt.ylim(0, 1)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# %% Expected Calibration Error

def expected_calibration_error(y_true, probabilities, n_bins=10):

    calibration_df = pd.DataFrame({
        "target": np.asarray(y_true),
        "probability": np.asarray(probabilities)
    })

    calibration_df["bin"] = pd.qcut(
        calibration_df["probability"],
        q=n_bins,
        duplicates="drop"
    )

    bin_stats = calibration_df.groupby(
        "bin",
        observed=True
    ).agg(
        mean_probability=("probability", "mean"),
        actual_frequency=("target", "mean"),
        count=("target", "size")
    )

    ece = (
        bin_stats["count"] / len(calibration_df) *
        abs(
            bin_stats["mean_probability"] -
            bin_stats["actual_frequency"]
        )
    ).sum()

    return ece


for name, probabilities in model_probabilities.items():

    ece = expected_calibration_error(
        y_val_nn, probabilities
    )

    print(f"{name}: ECE = {ece:.6f} ({ece:.2%})")

# %% Ensemble Models

ensemble_rf_xgb = (
    rf_probability + xgb_probability
) / 2

ensemble_all = (
    rf_probability +
    xgb_probability +
    nn_probability
) / 3

model_probabilities["RF + XGBoost"] = ensemble_rf_xgb

model_probabilities["RF + XGB + NN"] = ensemble_all

# %% Final Model Comparison

comparison_results = []

for name, probabilities in model_probabilities.items():

    predictions = (probabilities >= 0.5).astype(int)

    comparison_results.append({
        "Model": name,
        "Accuracy": accuracy_score(
            y_val_nn, predictions
        ),
        "Log Loss": log_loss(
            y_val_nn, probabilities
        ),
        "ROC-AUC": roc_auc_score(
            y_val_nn, probabilities
        ),
        "Brier Score": brier_score_loss(
            y_val_nn, probabilities
        ),
        "ECE": expected_calibration_error(
            y_val_nn, probabilities
        )
    })

comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values(
    by="Log Loss",
    ascending=True
)

print(comparison_df.to_string(index=False))
# %%
