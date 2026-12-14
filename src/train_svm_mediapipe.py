"""
train_svm_mediapipe.py
Trains an SVM on landmarks that WE extracted with MediaPipe (extract_landmarks.py).

  train      -> fit the model (only images where a hand was detected)
  validation -> measure accuracy and macro-F1
  test       -> NOT used here

Usage (from ~/Sign2Bangla):
    python src/train_svm_mediapipe.py
    python src/train_svm_mediapipe.py --C 30
"""

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ---------------------------------------------------------------
# 1. Options and paths
# ---------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--C", type=float, default=10.0)
args = parser.parse_args()

PROJECT_DIR = Path.home() / "Sign2Bangla"
LANDMARKS_PATH = PROJECT_DIR / "dataset/processed/mediapipe_landmarks.csv"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "svm_mediapipe.joblib"

feature_cols = [f"{axis}{i:02d}" for i in range(21) for axis in "xyz"]

# ---------------------------------------------------------------
# 2. Load our own landmarks and split them
# ---------------------------------------------------------------
df = pd.read_csv(LANDMARKS_PATH)

train_all = df[df["split"] == "train"]
val_all = df[df["split"] == "validation"]

# A model cannot be trained on images where no hand was found
train_df = train_all[train_all["detected"] == 1]
val_df = val_all[val_all["detected"] == 1]

print(f"Training images:   {len(train_all)} (hand found: {len(train_df)}, "
      f"skipped: {len(train_all) - len(train_df)})")
print(f"Validation images: {len(val_all)} (hand found: {len(val_df)})")

X_train = train_df[feature_cols].to_numpy(dtype=np.float64)
y_train = train_df["label"].to_numpy()
X_val = val_df[feature_cols].to_numpy(dtype=np.float64)
y_val = val_df["label"].to_numpy()

print(f"Missing values in training features: {int(np.isnan(X_train).sum())}")

# ---------------------------------------------------------------
# 3. Train the SVM (same settings as the CSV-landmark version)
# ---------------------------------------------------------------
model = make_pipeline(StandardScaler(), SVC(
    kernel="rbf", C=args.C, gamma="scale"))

print(f"\nTraining SVM (C={args.C})...")
start = time.time()
model.fit(X_train, y_train)
print(f"Training time: {time.time() - start:.1f}s")

# ---------------------------------------------------------------
# 4. Evaluate on the validation set
# ---------------------------------------------------------------
start = time.time()
val_pred = model.predict(X_val)
predict_seconds = time.time() - start

correct = (val_pred == y_val).sum()
acc = accuracy_score(y_val, val_pred)
macro_f1 = f1_score(y_val, val_pred, average="macro")

print(f"\nValidation accuracy (on images where a hand was found): {acc:.4f}")
print(f"Validation macro-F1: {macro_f1:.4f}")
print(
    f"Accuracy counting detection failures as wrong: {correct / len(val_all):.4f}")
print(
    f"Prediction time: {predict_seconds / len(X_val) * 1000:.3f} ms per sample (batch mode)")

# ---------------------------------------------------------------
# 5. Save the model and report its size
# ---------------------------------------------------------------
joblib.dump(model, MODEL_PATH)
print(
    f"\nModel saved: {MODEL_PATH.name} ({MODEL_PATH.stat().st_size / 1024:.0f} KB)")
print("SVM FINISHED")
