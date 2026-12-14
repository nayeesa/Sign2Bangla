"""
check_mediapipe.py
Runs MediaPipe Hands on a small random sample of images from one split and reports:
  - landmark detection failure rate
  - landmark extraction time (MediaPipe only, image loading excluded)
  - how closely MediaPipe's landmarks match the landmarks stored in the manifest CSV

Usage (from ~/Sign2Bangla):
    python src/check_mediapipe.py                 # 200 validation images
    python src/check_mediapipe.py --n 50
"""

import argparse
import time
from pathlib import Path

import mediapipe as mp
import numpy as np
import pandas as pd
from PIL import Image

# ---------------------------------------------------------------
# 1. Options
# ---------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=200,
                    help="number of images to test")
parser.add_argument("--split", default="validation")
args = parser.parse_args()

MANIFEST_PATH = Path.home() / "Sign2Bangla/dataset/processed/alphabet_manifest_split.csv"

# ---------------------------------------------------------------
# 2. Pick a random sample from the chosen split
# ---------------------------------------------------------------
df = pd.read_csv(MANIFEST_PATH)
df = df[df["split"] == args.split]
sample = df.sample(n=args.n, random_state=0)

feature_cols = [f"{axis}{i:02d}" for i in range(21) for axis in "xyz"]

print(f"Split: {args.split} | images tested: {len(sample)}")

# ---------------------------------------------------------------
# 3. Create the MediaPipe hand detector
# ---------------------------------------------------------------
hands = mp.solutions.hands.Hands(
    # each image is independent (no video tracking)
    static_image_mode=True,
    max_num_hands=1,               # our signs use a single hand
    min_detection_confidence=0.5,
)

# Warm-up: the very first call is slower, so we do not time it
first_image = np.array(Image.open(sample.iloc[0]["image_path"]).convert("RGB"))
hands.process(first_image)

# ---------------------------------------------------------------
# 4. Process every image
# ---------------------------------------------------------------
times_ms = []
differences = []
failures = 0

for _, row in sample.iterrows():
    image = np.array(Image.open(row["image_path"]).convert("RGB"))

    start = time.perf_counter()
    result = hands.process(image)
    times_ms.append((time.perf_counter() - start) * 1000)

    if result.multi_hand_landmarks is None:
        failures += 1
        continue

    points = result.multi_hand_landmarks[0].landmark
    mediapipe_values = np.array([[p.x, p.y, p.z] for p in points]).flatten()
    csv_values = row[feature_cols].to_numpy(dtype=np.float64)
    differences.append(np.abs(mediapipe_values - csv_values).mean())

hands.close()

# ---------------------------------------------------------------
# 5. Report
# ---------------------------------------------------------------
found = len(sample) - failures
print(f"\nHand detected:  {found} / {len(sample)}")
print(f"Failure rate:   {failures / len(sample) * 100:.2f}%")
print(f"Extraction time: mean {np.mean(times_ms):.1f} ms | median {np.median(times_ms):.1f} ms "
      f"| max {np.max(times_ms):.1f} ms")

if differences:
    differences = np.array(differences)
    print("\nMediaPipe vs CSV landmarks (mean absolute difference per image):")
    print(f"  average: {differences.mean():.5f}")
    print(
        f"  images with difference < 0.01: {(differences < 0.01).mean() * 100:.1f}%")

print("\nCHECK FINISHED")
