"""
extract_landmarks.py
Runs MediaPipe Hands on every image in the manifest (train, validation AND test)
and saves the 63 landmark values, whether a hand was found, and the extraction time.

The output file keeps the same split column, so the signer-independent split
is unchanged.

Usage (from ~/Sign2Bangla):
    python src/extract_landmarks.py --limit 200   # quick test on 200 random images
    python src/extract_landmarks.py               # full run (about 20-30 minutes)
"""

import argparse
import time
from pathlib import Path

import mediapipe as mp
import numpy as np
import pandas as pd
from PIL import Image

# ---------------------------------------------------------------
# 1. Options and paths
# ---------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None,
                    help="only process this many random images (quick test)")
args = parser.parse_args()

PROJECT_DIR = Path.home() / "Sign2Bangla"
MANIFEST_PATH = PROJECT_DIR / "dataset/processed/alphabet_manifest_split.csv"
OUT_NAME = "mediapipe_landmarks_quicktest.csv" if args.limit else "mediapipe_landmarks.csv"
OUT_PATH = PROJECT_DIR / "dataset/processed" / OUT_NAME

# ---------------------------------------------------------------
# 2. Load the manifest (we keep only the identifying columns)
# ---------------------------------------------------------------
df = pd.read_csv(MANIFEST_PATH)
df = df[["image_path", "signer_id", "sample_number", "label", "split"]]

if args.limit:
    df = df.sample(n=args.limit, random_state=0)

feature_cols = [f"{axis}{i:02d}" for i in range(21) for axis in "xyz"]
total = len(df)
print(f"Images to process: {total}")

# ---------------------------------------------------------------
# 3. MediaPipe detector (same settings as the earlier checks)
# ---------------------------------------------------------------
hands = mp.solutions.hands.Hands(
    static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

# Warm-up call (the first call is slower, so it is not timed)
hands.process(np.array(Image.open(df.iloc[0]["image_path"]).convert("RGB")))

# ---------------------------------------------------------------
# 4. Process every image
# ---------------------------------------------------------------
records = []
start_all = time.time()

for n, (_, row) in enumerate(df.iterrows(), start=1):
    image = np.array(Image.open(row["image_path"]).convert("RGB"))

    start = time.perf_counter()
    result = hands.process(image)
    extraction_ms = (time.perf_counter() - start) * 1000

    record = {
        "image_path": row["image_path"],
        "signer_id": row["signer_id"],
        "sample_number": row["sample_number"],
        "label": row["label"],
        "split": row["split"],
        "detected": 0 if result.multi_hand_landmarks is None else 1,
        "extraction_ms": extraction_ms,
    }

    if result.multi_hand_landmarks is None:
        # no hand found: leave empty
        values = [np.nan] * 63
    else:
        points = result.multi_hand_landmarks[0].landmark
        values = [v for p in points for v in (p.x, p.y, p.z)]

    record.update(dict(zip(feature_cols, values)))
    records.append(record)

    if n % 1000 == 0 or n == total:
        elapsed = time.time() - start_all
        eta = elapsed / n * (total - n)
        print(
            f"  {n}/{total} done | elapsed {elapsed / 60:.1f} min | about {eta / 60:.1f} min left")

hands.close()

# ---------------------------------------------------------------
# 5. Save and summarize
# ---------------------------------------------------------------
out = pd.DataFrame(records)
out.to_csv(OUT_PATH, index=False)

print(f"\nSaved: {OUT_PATH}")
print("\nPer split (detected = hand found):")
summary = out.groupby("split").agg(
    images=("detected", "size"),
    detected=("detected", "sum"),
    mean_extraction_ms=("extraction_ms", "mean"),
)
summary["failure_rate_%"] = (1 - summary["detected"] / summary["images"]) * 100
print(summary.round(2).to_string())
print("\nEXTRACTION FINISHED")
