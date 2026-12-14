"""
tune_svm_final.py
Last small tuning round for the landmark SVM, using the best feature version
from compare_svm_variants.py (norm_xy: wrist-relative, scaled, x and y only).

Trains on train (hand found), scores on validation. The test set is NOT used.

Usage (from ~/Sign2Bangla):
    python src/tune_svm_final.py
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
# 1. Load train and validation (only images where a hand was found)
# ---------------------------------------------------------------
df = pd.read_csv(LANDMARKS_PATH)
df = df[df["detected"] == 1]
train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "validation"]


# ---------------------------------------------------------------
# 2. norm_xy features: wrist-relative, scaled by hand size, x and y only
# ---------------------------------------------------------------
def norm_xy(X):
    points = X.reshape(-1, 21, 3)
    relative = points - points[:, 0:1, :]
    scale = np.linalg.norm(relative[:, 9, :2], axis=1)
    scale[scale == 0] = 1.0
    relative = relative / scale[:, None, None]
    return relative[:, :, :2].reshape(len(X), -1)


X_train = norm_xy(train_df[feature_cols].to_numpy(dtype=np.float64))
X_val = norm_xy(val_df[feature_cols].to_numpy(dtype=np.float64))
y_train = train_df["label"].to_numpy()
y_val = val_df["label"].to_numpy()

# ---------------------------------------------------------------
# 3. Try every C / gamma combination
# ---------------------------------------------------------------
results = []

for C in [30, 100, 300, 1000]:
    # 0.024 is about the default ("scale")
    for gamma in [0.006, 0.012, 0.024, 0.048]:
        model = make_pipeline(StandardScaler(), SVC(
            kernel="rbf", C=C, gamma=gamma))

        start = time.time()
        model.fit(X_train, y_train)
        train_seconds = time.time() - start

        pred = model.predict(X_val)
        acc = accuracy_score(y_val, pred)
        f1 = f1_score(y_val, pred, average="macro")

        results.append((C, gamma, acc, f1, train_seconds))
        print(f"done: C={C:<5} gamma={gamma:<6} val acc {acc:.4f}")

# ---------------------------------------------------------------
# 4. Table, best first
# ---------------------------------------------------------------
results.sort(key=lambda r: r[2], reverse=True)

print("\nResults (best validation accuracy first):")
print(f"{'C':<7}{'gamma':<8}{'val acc':<10}{'macro-F1':<10}{'train sec':<10}")
for C, gamma, acc, f1, secs in results:
    print(f"{C:<7}{gamma:<8}{acc:<10.4f}{f1:<10.4f}{secs:<10.1f}")

print("\nTUNING FINISHED")

