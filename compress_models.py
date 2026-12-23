# %% Imports

import joblib
import numpy as np
import pandas as pd
import gc

from pathlib import Path

from config import (
    MODEL_DIR,
    RF_MODEL_PATH,
    REPLAY_DATA_PATH
)


# %% File Paths

original_path = RF_MODEL_PATH

compressed_path = (
    MODEL_DIR / "random_forest_compressed.joblib"
)


# %% Load Model

rf_bundle = joblib.load(original_path)

original_size = (
    original_path.stat().st_size / 1024**2
)

print(
    f"Original size: {original_size:.2f} MiB"
)


# %% Prepare Reference Predictions

replay_df = pd.read_parquet(
    REPLAY_DATA_PATH
)

features = rf_bundle[
    "preprocessor"
].feature_names_in_

X_check = replay_df[list(features)]

X_check_encoded = rf_bundle[
    "preprocessor"
].transform(X_check)

X_check_encoded = X_check_encoded[
    :, rf_bundle["feature_mask"]
]

original_probs = rf_bundle[
    "model"
].predict_proba(X_check_encoded)


# %% Compress Model

joblib.dump(
    rf_bundle,
    compressed_path,
    compress=3
)

compressed_size = (
    compressed_path.stat().st_size / 1024**2
)

reduction = (
    1 - compressed_size / original_size
) * 100

print(
    f"Compressed size: {compressed_size:.2f} MiB"
)

print(
    f"Size reduction: {reduction:.2f}%"
)


# %% Release Memory

del rf_bundle

gc.collect()


# %% Verify Compressed Model

compressed_bundle = joblib.load(
    compressed_path
)

compressed_probs = compressed_bundle[
    "model"
].predict_proba(X_check_encoded)

max_difference = np.max(
    np.abs(
        original_probs - compressed_probs
    )
)

np.testing.assert_allclose(
    original_probs,
    compressed_probs,
    rtol=1e-12,
    atol=1e-12
)

print(
    "Maximum probability difference:",
    max_difference
)

print(
    "Compression verification: PASSED"
)

# %% Replace Original Model

import shutil
from pathlib import Path

original_path = Path(
    "models/random_forest_final.joblib"
)

compressed_path = Path(
    "models/random_forest_compressed.joblib"
)

backup_dir = (
    Path.cwd().parent / "nfl-model-backup"
)

backup_dir.mkdir(exist_ok=True)

backup_path = (
    backup_dir / "random_forest_uncompressed.joblib"
)

assert compressed_path.exists()
assert not backup_path.exists(), "Backup already exists"

# Backup original model outside the project

shutil.copy2(
    original_path,
    backup_path
)

# Replace original with compressed model

compressed_path.replace(original_path)

print("Compressed model successfully installed.")

print(
    f"New model size: "
    f"{original_path.stat().st_size / 1024**2:.2f} MiB"
)

print("Backup:", backup_path)
# %%
