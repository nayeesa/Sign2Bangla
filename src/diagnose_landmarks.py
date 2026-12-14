"""
diagnose_landmarks.py
Finds out why MediaPipe's landmarks differ from the landmarks stored in the manifest CSV.
Tests three explanations on 50 validation images and prints the difference per axis.

Usage (from ~/Sign2Bangla):
    python src/diagnose_landmarks.py
"""

from pathlib import Path

import mediapipe as mp
import numpy as np
import pandas as pd
from PIL import Image

MANIFEST_PATH = Path.home() / "Sign2Bangla/dataset/processed/alphabet_manifest_split.csv"

df = pd.read_csv(MANIFEST_PATH)
sample = df[df["split"] == "validation"].sample(n=50, random_state=0)
feature_cols = [f"{axis}{i:02d}" for i in range(21) for axis in "xyz"]

hands = mp.solutions.hands.Hands(
    static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)


def get_landmarks(image):
    """Returns a (21, 3) array of MediaPipe landmarks, or None if no hand is found."""
    result = hands.process(image)
    if result.multi_hand_landmarks is None:
        return None
    points = result.multi_hand_landmarks[0].landmark
    return np.array([[p.x, p.y, p.z] for p in points])


diff_direct, diff_flip_x, diff_flip_image = [], [], []
shown_example = False

for _, row in sample.iterrows():
    image = np.array(Image.open(row["image_path"]).convert("RGB"))
    csv_points = row[feature_cols].to_numpy(dtype=np.float64).reshape(21, 3)

    mp_points = get_landmarks(image)
    if mp_points is None:
        continue

    # Explanation 1: compare directly
    diff_direct.append(np.abs(mp_points - csv_points).mean(axis=0))

    # Explanation 2: flip the x coordinate of MediaPipe's result
    flipped = mp_points.copy()
    flipped[:, 0] = 1.0 - flipped[:, 0]
    diff_flip_x.append(np.abs(flipped - csv_points).mean(axis=0))

    # Explanation 3: run MediaPipe on a left-right flipped copy of the image
    mp_flipped_image = get_landmarks(np.ascontiguousarray(image[:, ::-1]))
    if mp_flipped_image is not None:
        diff_flip_image.append(
            np.abs(mp_flipped_image - csv_points).mean(axis=0))

    if not shown_example:
        print("Example image, wrist landmark (x, y, z):")
        print("  CSV:       ", np.round(csv_points[0], 4))
        print("  MediaPipe: ", np.round(mp_points[0], 4))
        print(
            f"  Image size (width, height): {image.shape[1]} x {image.shape[0]}")
        shown_example = True

hands.close()


def report(name, diffs):
    diffs = np.array(diffs)
    per_axis = diffs.mean(axis=0)
    print(f"{name:<45} x={per_axis[0]:.4f}  y={per_axis[1]:.4f}  z={per_axis[2]:.4f}  "
          f"overall={per_axis.mean():.4f}")


print("\nAverage difference from the CSV landmarks (smaller = closer match):")
report("1. Direct comparison", diff_direct)
report("2. MediaPipe x flipped (x -> 1 - x)", diff_flip_x)
report("3. MediaPipe run on a mirrored image", diff_flip_image)
print("\nDIAGNOSIS FINISHED")
