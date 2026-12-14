"""
train_svm_landmarks.py
Trains an SVM on the 63 hand-landmark features (21 landmarks x 3 coordinates).

Uses the SAME manifest and SAME signer-independent split as the MobileNet runs:
  train      -> fit the model
  validation -> measure accuracy and macro-F1
  test       -> NOT used here

Usage (from ~/Sign2Bangla):
    python src/train_svm_landmarks.py --quick       # small and fast, to check it works
    python src/train_svm_landmarks.py               # full run, raw coordinates
    python src/train_svm_landmarks.py --normalize   # full run, wrist-relative coordinates
"""

import argparse
import time

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ---------------------------------------------------------------
# 1. Options
# ---------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--quick", action="store_true",
                    help="use only 3000 training and 1000 validation samples")
parser.add_argument("--normalize", action="store_true",
                    help="make landmarks relative to the wrist and scale by hand size")
parser.add_argument("--C", type=float, default=10.0)
args = parser.parse_args()

PROJECT_DIR = Path.home() / "Sign2Bangla"
MANIFEST_PATH = PROJECT_DIR / "dataset/processed/alphabet_manifest_split.csv"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

name = "svm_landmarks"
if args.normalize:
    name += "_norm"
if args.quick:
    name += "_quicktest"
MODEL_PATH = MODEL_DIR / (name + ".joblib")

# ---------------------------------------------------------------
# 2. Load the manifest and pick the 63 landmark columns
# ---------------------------------------------------------------
df = pd.read_csv(MANIFEST_PATH)

feature_cols = [f"{axis}{i:02d}" for i in range(21) for axis in "xyz"]
assert len(feature_cols) == 63

train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "validation"]

if args.quick:
    train_df = train_df.sample(n=3000, random_state=0)
    val_df = val_df.sample(n=1000, random_state=0)

print(f"Training samples:   {len(train_df)}")
print(f"Validation samples: {len(val_df)}")
print(f"Missing landmark values: {int(df[feature_cols].isna().sum().sum())}")


# ---------------------------------------------------------------
# 3. Turn the table into numbers (optionally normalized)
# ---------------------------------------------------------------
def get_features(frame):
    X = frame[feature_cols].to_numpy(dtype=np.float64)

    if args.normalize:
        pts = X.reshape(-1, 21, 3)
        # wrist becomes (0, 0, 0)
        pts = pts - pts[:, 0:1, :]
        # wrist -> middle finger base
        scale = np.linalg.norm(pts[:, 9, :2], axis=1)
        scale[scale == 0] = 1.0
        pts = pts / scale[:, None, None]
        X = pts.reshape(-1, 63)

    return X


X_train, y_train = get_features(train_df), train_df["label"].to_numpy()
X_val, y_val = get_features(val_df), val_df["label"].to_numpy()

# ---------------------------------------------------------------
# 4. Train the SVM (scaler is fitted on the training data only)
# ---------------------------------------------------------------
model = make_pipeline(StandardScaler(), SVC(
    kernel="rbf", C=args.C, gamma="scale"))

print(
    f"\nTraining SVM (normalize={args.normalize}, C={args.C})... this can take a few minutes.")
start = time.time()
model.fit(X_train, y_train)
train_seconds = time.time() - start
print(f"Training time: {train_seconds:.1f}s")

# ---------------------------------------------------------------
# 5. Evaluate on the validation set
# ---------------------------------------------------------------
start = time.time()
val_pred = model.predict(X_val)
predict_seconds = time.time() - start

val_acc = accuracy_score(y_val, val_pred)
val_f1 = f1_score(y_val, val_pred, average="macro")

print(f"\nValidation accuracy: {val_acc:.4f}")
print(f"Validation macro-F1: {val_f1:.4f}")
print(
    f"Prediction time: {predict_seconds / len(X_val) * 1000:.3f} ms per sample (batch mode)")

# ---------------------------------------------------------------
# 6. Save the model and report its size
# ---------------------------------------------------------------
joblib.dump(model, MODEL_PATH)
print(
    f"\nModel saved: {MODEL_PATH.name} ({MODEL_PATH.stat().st_size / 1024:.0f} KB)")
print("SVM FINISHED")
