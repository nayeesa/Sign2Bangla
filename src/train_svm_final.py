"""
train_svm_final.py
Trains and saves the FINAL landmark SVM with the frozen settings:
    features: norm_xy (wrist-relative, scaled, x and y only)
    SVM:      RBF kernel, C = 30, gamma = 0.048

The saved model is a complete pipeline: feature building, scaling, then the SVM.
It is trained on the training split only. The test set is NOT used here.

Usage (from ~/Sign2Bangla):
    python src/train_svm_final.py
"""

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from landmark_features import norm_xy

PROJECT_DIR = Path.home() / "Sign2Bangla"
LANDMARKS_PATH = PROJECT_DIR / "dataset/processed/mediapipe_landmarks.csv"
MODEL_PATH = PROJECT_DIR / "models/svm_final.joblib"
feature_cols = [f"{axis}{i:02d}" for i in range(21) for axis in "xyz"]

# ---------------------------------------------------------------
# 1. Load train (hand found) and validation
# ---------------------------------------------------------------
df = pd.read_csv(LANDMARKS_PATH)
df = df[df["detected"] == 1]
train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "validation"]

X_train = train_df[feature_cols].to_numpy(dtype=np.float64)
y_train = train_df["label"].to_numpy()
X_val = val_df[feature_cols].to_numpy(dtype=np.float64)
y_val = val_df["label"].to_numpy()

# ---------------------------------------------------------------
# 2. The complete pipeline: features, scaling, SVM
# ---------------------------------------------------------------
model = make_pipeline(
    FunctionTransformer(norm_xy),
    StandardScaler(),
    SVC(kernel="rbf", C=30, gamma=0.048),
)

start = time.time()
model.fit(X_train, y_train)
print(
    f"Training time: {time.time() - start:.1f}s (training samples: {len(X_train)})")

# ---------------------------------------------------------------
# 3. Sanity check on validation (should match the tuning result)
# ---------------------------------------------------------------
pred = model.predict(X_val)
print(f"Validation accuracy: {accuracy_score(y_val, pred):.4f}")
print(f"Validation macro-F1: {f1_score(y_val, pred, average='macro'):.4f}")

# ---------------------------------------------------------------
# 4. Save
# ---------------------------------------------------------------
joblib.dump(model, MODEL_PATH)
print(
    f"\nModel saved: {MODEL_PATH.name} ({MODEL_PATH.stat().st_size / 1024:.0f} KB)")
print("FINAL SVM SAVED")
