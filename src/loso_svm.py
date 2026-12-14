"""
loso_svm.py
Leave-one-signer-out evaluation of the landmark SVM on the 9 NON-TEST signers.
The test signer (User 09) is excluded completely.

Compares two feature versions:
  norm_xy : wrist at the origin, scaled by hand size, x and y only (the current features)
  rot_xy  : the same, plus the hand is rotated so that the wrist -> middle knuckle
            line points straight up

SVM settings are the frozen ones (C=30, gamma=0.048). Nothing is saved.

Usage (from ~/Sign2Bangla):
    python src/loso_svm.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from landmark_features import norm_xy

LANDMARKS_PATH = Path.home() / "Sign2Bangla/dataset/processed/mediapipe_landmarks.csv"
feature_cols = [f"{axis}{i:02d}" for i in range(21) for axis in "xyz"]

# images are 640 x 480, MediaPipe x and y are fractions of width and height
ASPECT = 640 / 480


def rot_xy(X):
    """norm_xy plus rotation alignment (wrist -> middle knuckle points up)."""
    points = np.asarray(X, dtype=np.float64).reshape(-1, 21, 3)
    xy = points[:, :, :2].copy()
    # make x and y the same unit
    xy[:, :, 0] *= ASPECT

    xy = xy - xy[:, 0:1, :]                                 # wrist to (0, 0)
    # middle-finger base
    knuckle = xy[:, 9, :]
    length = np.linalg.norm(knuckle, axis=1)
    length[length == 0] = 1.0
    # scale by hand size
    xy = xy / length[:, None, None]

    # angle that turns the knuckle direction to "up" (0, -1) in image coordinates
    angle = -np.pi / 2 - np.arctan2(xy[:, 9, 1], xy[:, 9, 0])
    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
    x_new = cos * xy[:, :, 0] - sin * xy[:, :, 1]
    y_new = sin * xy[:, :, 0] + cos * xy[:, :, 1]

    return np.stack([x_new, y_new], axis=2).reshape(len(points), -1)


# ---------------------------------------------------------------
# 1. Load the data; exclude the test signer completely
# ---------------------------------------------------------------
df = pd.read_csv(LANDMARKS_PATH)
df = df[(df["detected"] == 1) & (df["split"] != "test")].copy()
df["user"] = df["signer_id"].str.split(" - ").str[0]

users = sorted(df["user"].unique())
print(f"Signers used ({len(users)}): {', '.join(users)}")
print(f"Samples: {len(df)}\n")

X_all = df[feature_cols].to_numpy(dtype=np.float64)
y_all = df["label"].to_numpy()

# ---------------------------------------------------------------
# 2. Leave one signer out, for both feature versions
# ---------------------------------------------------------------
variants = {"norm_xy": norm_xy, "rot_xy": rot_xy}
results = {name: [] for name in variants}

for user in users:
    held_out = (df["user"] == user).to_numpy()
    row = f"held-out {user}:"

    for name, function in variants.items():
        model = make_pipeline(
            FunctionTransformer(function),
            StandardScaler(),
            SVC(kernel="rbf", C=30, gamma=0.048),
        )
        model.fit(X_all[~held_out], y_all[~held_out])
        pred = model.predict(X_all[held_out])

        acc = accuracy_score(y_all[held_out], pred)
        f1 = f1_score(y_all[held_out], pred, average="macro")
        results[name].append((acc, f1))
        row += f"  {name} acc {acc:.3f} (F1 {f1:.3f})"

    print(row)

# ---------------------------------------------------------------
# 3. Summary table
# ---------------------------------------------------------------
print("\n========== LEAVE-ONE-SIGNER-OUT SUMMARY (9 signers, test signer excluded) ==========")
print(f"{'features':<10}{'mean acc':<11}{'std':<8}{'min':<8}{'max':<8}{'mean macro-F1':<14}")
for name, values in results.items():
    accs = np.array([a for a, _ in values])
    f1s = np.array([f for _, f in values])
    print(f"{name:<10}{accs.mean():<11.3f}{accs.std():<8.3f}{accs.min():<8.3f}{accs.max():<8.3f}{f1s.mean():<14.3f}")

better = sum(r[0] > n[0]
             for r, n in zip(results["rot_xy"], results["norm_xy"]))
print(f"\nrot_xy beats norm_xy for {better} of {len(users)} signers")
print("LOSO FINISHED")

