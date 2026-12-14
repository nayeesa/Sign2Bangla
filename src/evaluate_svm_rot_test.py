"""
evaluate_svm_rot_test.py
POST-HOC FOLLOW-UP: the landmark SVM with rotation-aligned features (rot_xy), evaluated once
on the test signer (User 09). The main result of the project remains the frozen norm_xy SVM.

Same frozen SVM settings (C=30, gamma=0.048), trained on the training split only.
Saves the test predictions to results/svm_rot_test_predictions.csv.

Usage (from ~/Sign2Bangla):
    python src/evaluate_svm_rot_test.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

PROJECT_DIR = Path.home() / "Sign2Bangla"
LANDMARKS_PATH = PROJECT_DIR / "dataset/processed/mediapipe_landmarks.csv"
PREDICTIONS_PATH = PROJECT_DIR / "results/svm_rot_test_predictions.csv"
feature_cols = [f"{axis}{i:02d}" for i in range(21) for axis in "xyz"]

ASPECT = 640 / 480          # images are 640 x 480


def rot_xy(X):
    """Identical to rot_xy in loso_svm.py: wrist at the origin, scaled by hand size,
    rotated so that the wrist -> middle knuckle line points straight up, x and y only."""
    points = np.asarray(X, dtype=np.float64).reshape(-1, 21, 3)
    xy = points[:, :, :2].copy()
    xy[:, :, 0] *= ASPECT

    xy = xy - xy[:, 0:1, :]
    length = np.linalg.norm(xy[:, 9, :], axis=1)
    length[length == 0] = 1.0
    xy = xy / length[:, None, None]

    angle = -np.pi / 2 - np.arctan2(xy[:, 9, 1], xy[:, 9, 0])
    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
    x_new = cos * xy[:, :, 0] - sin * xy[:, :, 1]
    y_new = sin * xy[:, :, 0] + cos * xy[:, :, 1]

    return np.stack([x_new, y_new], axis=2).reshape(len(points), -1)


# ---------------------------------------------------------------
# 1. Load train, validation and test (only images where a hand was found)
# ---------------------------------------------------------------
df = pd.read_csv(LANDMARKS_PATH)
df = df[df["detected"] == 1]

parts = {name: df[df["split"] == name]
         for name in ["train", "validation", "test"]}

# ---------------------------------------------------------------
# 2. Train the rot_xy SVM (frozen settings, no tuning)
# ---------------------------------------------------------------
model = make_pipeline(
    FunctionTransformer(rot_xy),
    StandardScaler(),
    SVC(kernel="rbf", C=30, gamma=0.048),
)
model.fit(parts["train"][feature_cols].to_numpy(
    dtype=np.float64), parts["train"]["label"].to_numpy())

# ---------------------------------------------------------------
# 3. Evaluate
# ---------------------------------------------------------------
print("========== POST-HOC FOLLOW-UP: rot_xy SVM ==========")
for name in ["validation", "test"]:
    X = parts[name][feature_cols].to_numpy(dtype=np.float64)
    y = parts[name]["label"].to_numpy()
    pred = model.predict(X)
    print(f"{name:<11} accuracy {accuracy_score(y, pred):.4f} | macro-F1 {f1_score(y, pred, average='macro'):.4f}")

    if name == "test":
        pd.DataFrame({"true_label": y, "pred_label": pred}
                     ).to_csv(PREDICTIONS_PATH, index=False)
        recall = (pred == y)
        recall = pd.Series(recall).groupby(y).mean()
        print("\nTest recall for the signs that failed before:")
        for c in [6, 7, 8, 9, 29]:
            print(f"  sign {c}: {recall[c]:.2f}")
        weak = recall[recall < 0.5]
        print("Signs with test recall below 50%: " +
              (", ".join(f"{c} ({v:.2f})" for c, v in weak.items()) if len(weak) else "none"))

print("\nFor reference, the frozen norm_xy SVM: validation 0.7338 / 0.7021, test 0.7508 / 0.7330 (accuracy / macro-F1)")
print(f"Predictions saved to: {PREDICTIONS_PATH}")
print("FOLLOW-UP FINISHED")
