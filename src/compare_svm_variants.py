"""
compare_svm_variants.py
Trains several SVMs on our own MediaPipe landmarks with different feature versions
and different C values, and prints a table of validation results.

Uses train (hand found) for fitting and validation for scoring.
The test set is NOT used.

Usage (from ~/Sign2Bangla):
    python src/compare_svm_variants.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

LANDMARKS_PATH = Path.home() / "Sign2Bangla/dataset/processed/mediapipe_landmarks.csv"
feature_cols = [f"{axis}{i:02d}" for i in range(21) for axis in "xyz"]

# ---------------------------------------------------------------
# 1. Load the data (train and validation only)
# ---------------------------------------------------------------
df = pd.read_csv(LANDMARKS_PATH)
df = df[df["detected"] == 1]

train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "validation"]

X_train_raw = train_df[feature_cols].to_numpy(dtype=np.float64)
X_val_raw = val_df[feature_cols].to_numpy(dtype=np.float64)
y_train = train_df["label"].to_numpy()
y_val = val_df["label"].to_numpy()

print(
    f"Training samples: {len(train_df)} | Validation samples: {len(val_df)}\n")


# ---------------------------------------------------------------
# 2. Four ways of building the features
# ---------------------------------------------------------------
def make_features(X, kind):
    # (samples, 21 landmarks, xyz)
    points = X.reshape(-1, 21, 3)

    if kind == "raw":
        return X
    if kind == "raw_xy":
        return points[:, :, :2].reshape(len(X), -1)

    # normalized versions: wrist at (0, 0, 0), divided by the wrist-to-middle-knuckle distance
    relative = points - points[:, 0:1, :]
    scale = np.linalg.norm(relative[:, 9, :2], axis=1)
    scale[scale == 0] = 1.0
    relative = relative / scale[:, None, None]

    if kind == "norm":
        return relative.reshape(len(X), -1)
    if kind == "norm_xy":
        return relative[:, :, :2].reshape(len(X), -1)


# ---------------------------------------------------------------
# 3. Try every combination
# ---------------------------------------------------------------
results = []

for kind in ["raw", "raw_xy", "norm", "norm_xy"]:
    X_train = make_features(X_train_raw, kind)
    X_val = make_features(X_val_raw, kind)

    for C in [1, 10, 100]:
        model = make_pipeline(StandardScaler(), SVC(
            kernel="rbf", C=C, gamma="scale"))

        start = time.time()
        model.fit(X_train, y_train)
        train_seconds = time.time() - start

        pred = model.predict(X_val)
        acc = accuracy_score(y_val, pred)
        f1 = f1_score(y_val, pred, average="macro")

        results.append((kind, C, acc, f1, train_seconds))
        print(f"done: {kind:<8} C={C:<4} val acc {acc:.4f}")

# ---------------------------------------------------------------
# 4. Print the table, best first
# ---------------------------------------------------------------
results.sort(key=lambda r: r[2], reverse=True)

print("\nResults (best validation accuracy first):")
print(f"{'features':<10}{'C':<7}{'val acc':<10}{'macro-F1':<10}{'train sec':<10}")
for kind, C, acc, f1, secs in results:
    print(f"{kind:<10}{C:<7}{acc:<10.4f}{f1:<10.4f}{secs:<10.1f}")

print("\nCOMPARISON FINISHED")
