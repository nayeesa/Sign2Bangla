"""
evaluate_svm_test.py
FINAL evaluation of the landmark pipeline (MediaPipe + SVM) on the TEST split (User 09).
Run once. The result is reported as it is; no tuning happens after this.

Measures: accuracy, macro-F1, failure rate, model size, and end-to-end time per image
(image loading, MediaPipe extraction, SVM prediction).
Saves all predictions to results/svm_test_predictions.csv.

Usage (from ~/Sign2Bangla):
    python src/evaluate_svm_test.py
"""

import time
from pathlib import Path

import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

import landmark_features  # needed so the saved model can find the norm_xy function

PROJECT_DIR = Path.home() / "Sign2Bangla"
MANIFEST_PATH = PROJECT_DIR / "dataset/processed/alphabet_manifest_split.csv"
LANDMARKS_PATH = PROJECT_DIR / "dataset/processed/mediapipe_landmarks.csv"
MODEL_PATH = PROJECT_DIR / "models/svm_final.joblib"
PREDICTIONS_PATH = PROJECT_DIR / "results/svm_test_predictions.csv"

feature_cols = [f"{axis}{i:02d}" for i in range(21) for axis in "xyz"]

model = joblib.load(MODEL_PATH)

# ---------------------------------------------------------------
# 1. Accuracy and macro-F1 on the whole test set (saved landmarks)
# ---------------------------------------------------------------
df = pd.read_csv(LANDMARKS_PATH)
test_all = df[df["split"] == "test"]
test_found = test_all[test_all["detected"] == 1]

X_test = test_found[feature_cols].to_numpy(dtype=np.float64)
y_test = test_found["label"].to_numpy()

pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)
macro_f1 = f1_score(y_test, pred, average="macro")
failure_rate = (1 - len(test_found) / len(test_all)) * 100
# a failed detection counts as wrong
acc_with_failures = (pred == y_test).sum() / len(test_all)

pd.DataFrame({"true_label": y_test, "pred_label": pred}
             ).to_csv(PREDICTIONS_PATH, index=False)

# ---------------------------------------------------------------
# 2. Model size (SVM file and the MediaPipe hand models it depends on)
# ---------------------------------------------------------------
svm_kb = MODEL_PATH.stat().st_size / 1024

mediapipe_kb = 0.0
mediapipe_files = []
modules_dir = Path(mp.__file__).parent / "modules"
for folder in ["palm_detection", "hand_landmark"]:
    # the "full" models are the default
    for f in sorted((modules_dir / folder).glob("*full*.tflite")):
        mediapipe_files.append((f.name, f.stat().st_size / 1024))
        mediapipe_kb += f.stat().st_size / 1024

# ---------------------------------------------------------------
# 3. End-to-end time for one image (same 200 test images as the MobileNet timing)
# ---------------------------------------------------------------
manifest = pd.read_csv(MANIFEST_PATH)
paths = manifest[manifest["split"] == "test"]["image_path"].sample(
    n=200, random_state=0).tolist()

hands = mp.solutions.hands.Hands(
    static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

# Warm-up, not timed
warm_image = np.array(Image.open(paths[0]).convert("RGB"))
for _ in range(3):
    hands.process(warm_image)
model.predict(np.zeros((1, 63)))

load_ms, extract_ms, svm_ms = [], [], []
timing_failures = 0

for path in paths:
    t0 = time.perf_counter()
    image = np.array(Image.open(path).convert("RGB"))
    t1 = time.perf_counter()
    result = hands.process(image)
    t2 = time.perf_counter()

    if result.multi_hand_landmarks is None:
        timing_failures += 1
        continue

    points = result.multi_hand_landmarks[0].landmark
    x = np.array([[v for p in points for v in (p.x, p.y, p.z)]])
    model.predict(x)
    t3 = time.perf_counter()

    load_ms.append((t1 - t0) * 1000)
    extract_ms.append((t2 - t1) * 1000)
    svm_ms.append((t3 - t2) * 1000)

hands.close()

# ---------------------------------------------------------------
# 4. Report
# ---------------------------------------------------------------
print("\n========== MEDIAPIPE + SVM: TEST RESULTS ==========")
print(f"Test accuracy (hand found):          {acc:.4f}")
print(f"Test accuracy (failures count wrong): {acc_with_failures:.4f}")
print(f"Test macro-F1:                       {macro_f1:.4f}")
print(f"Landmark detection failure rate:     {failure_rate:.2f}% "
      f"({len(test_all) - len(test_found)} of {len(test_all)} test images)")

print(f"\nSVM model file size:  {svm_kb:.0f} KB")
if mediapipe_files:
    for name, kb in mediapipe_files:
        print(f"  MediaPipe model {name}: {kb:.0f} KB")
    print(f"MediaPipe hand models total: {mediapipe_kb:.0f} KB")
    print(f"SVM + MediaPipe models:      {svm_kb + mediapipe_kb:.0f} KB")
else:
    print("  (MediaPipe model files not found in the expected folder)")

print(
    f"\nTiming on 200 test images, one at a time (detection failures in this sample: {timing_failures}):")
print(f"  Image loading:                    mean {np.mean(load_ms):.1f} ms")
print(
    f"  MediaPipe landmark extraction:    mean {np.mean(extract_ms):.1f} ms | median {np.median(extract_ms):.1f} ms")
print(f"  SVM prediction:                   mean {np.mean(svm_ms):.2f} ms")
print(
    f"  Total per image:                  mean {np.mean(load_ms) + np.mean(extract_ms) + np.mean(svm_ms):.1f} ms")

print(f"\nPredictions saved to: {PREDICTIONS_PATH}")
print("EVALUATION FINISHED")
