"""
diagnose_hard_classes.py
Investigates why the SVM fails on signs 6, 7, 8, 9 (all predicted as 29) on the test signer.

1. Per-class recall of the final SVM on validation (User 08) and test (User 09).
2. A picture sheet: one image each of signs 6, 7, 8, 9, 29 from train, validation and test.

Uses the saved model and saved landmarks. Nothing is re-trained.

Usage (from ~/Sign2Bangla):
    python src/diagnose_hard_classes.py
"""

import landmark_features  # needed so the saved model can find norm_xy
from PIL import Image
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")


PROJECT_DIR = Path.home() / "Sign2Bangla"
LANDMARKS_PATH = PROJECT_DIR / "dataset/processed/mediapipe_landmarks.csv"
MODEL_PATH = PROJECT_DIR / "models/svm_final.joblib"
FIG = PROJECT_DIR / "results/figures"
FIG.mkdir(parents=True, exist_ok=True)

feature_cols = [f"{axis}{i:02d}" for i in range(21) for axis in "xyz"]

df = pd.read_csv(LANDMARKS_PATH)
model = joblib.load(MODEL_PATH)


# ---------------------------------------------------------------
# 1. Per-class recall on validation and test
# ---------------------------------------------------------------
def predict_split(split):
    part = df[(df["split"] == split) & (df["detected"] == 1)].copy()
    part["pred"] = model.predict(part[feature_cols].to_numpy(dtype=np.float64))
    return part


val_part = predict_split("validation")
test_part = predict_split("test")

val_recall = (val_part["pred"] == val_part["label"]
              ).groupby(val_part["label"]).mean()
test_recall = (test_part["pred"] == test_part["label"]
               ).groupby(test_part["label"]).mean()

print("Classes where recall is below 50% on validation or test")
print(f"{'class':<7}{'val recall':<12}{'test recall':<13}{'most common test prediction':<28}")

for c in sorted(df["label"].unique()):
    v, t = val_recall.get(c, np.nan), test_recall.get(c, np.nan)
    if min(v, t) < 0.5:
        most_common = test_part[test_part["label"]
                                == c]["pred"].value_counts().index[0]
        print(f"{c:<7}{v:<12.2f}{t:<13.2f}{most_common:<28}")

print(f"\nOverall recall: validation {(val_part['pred'] == val_part['label']).mean():.4f} | "
      f"test {(test_part['pred'] == test_part['label']).mean():.4f}")

# ---------------------------------------------------------------
# 2. Picture sheet: signs 6, 7, 8, 9, 29 from train, validation and test
# ---------------------------------------------------------------
focus = [6, 7, 8, 9, 29]
splits = ["train", "validation", "test"]

fig, axes = plt.subplots(len(focus), len(splits), figsize=(9, 3 * len(focus)))

for r, c in enumerate(focus):
    for k, split in enumerate(splits):
        part = df[(df["label"] == c) & (df["split"] == split)]
        row = part.sample(n=1, random_state=0).iloc[0]
        image = Image.open(row["image_path"]).convert("RGB")

        axes[r, k].imshow(image)
        axes[r, k].axis("off")
        user = row["signer_id"].split(" - ")[0]
        axes[r, k].set_title(f"sign {c} | {split} | {user}", fontsize=9)

fig.tight_layout()
fig.savefig(FIG / "hard_classes_montage.png", dpi=110)
plt.close(fig)

print(f"\nPicture sheet saved: {FIG / 'hard_classes_montage.png'}")
print("DIAGNOSIS FINISHED")
