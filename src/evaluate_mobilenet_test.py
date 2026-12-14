"""
evaluate_mobilenet_test.py
FINAL evaluation of the MobileNetV3-Small model on the TEST split (signer User 09).
Run once. The result is reported as it is; no tuning happens after this.

Measures: accuracy, macro-F1, model size, and single-image inference time.
Saves all predictions to results/mobilenet_test_predictions.csv.

Usage (from ~/Sign2Bangla):
    python src/evaluate_mobilenet_test.py
"""

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torchvision import models

# Reuse the verified pipeline: same test data, same preprocessing
from prepare_images import test_loader, test_df, classes, image_transform, PROJECT_DIR

MODEL_PATH = PROJECT_DIR / "models/mobilenet_aug_best.pth"
PREDICTIONS_PATH = PROJECT_DIR / "results/mobilenet_test_predictions.csv"

# ---------------------------------------------------------------
# 1. Load the saved model
# ---------------------------------------------------------------
checkpoint = torch.load(MODEL_PATH, map_location="cpu")

# structure only, no download needed
model = models.mobilenet_v3_small(weights=None)
model.classifier[3] = nn.Linear(1024, len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

saved_classes = [int(c) for c in checkpoint["classes"]]
print(f"Loaded {MODEL_PATH.name} (best epoch {checkpoint['epoch']}, "
      f"validation accuracy {checkpoint['val_acc']:.4f})")
print(
    f"Class list matches the pipeline: {saved_classes == [int(c) for c in classes]}")

# ---------------------------------------------------------------
# 2. Accuracy and macro-F1 on the whole test set
# ---------------------------------------------------------------
all_true, all_pred = [], []

print(f"\nEvaluating on {len(test_loader.dataset)} test images...")
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        all_pred.extend(outputs.argmax(dim=1).tolist())
        all_true.extend(labels.tolist())

test_acc = accuracy_score(all_true, all_pred)
test_f1 = f1_score(all_true, all_pred, average="macro")

# Save predictions (as the original label values) for the confusion matrix later
pd.DataFrame({
    "true_label": [classes[i] for i in all_true],
    "pred_label": [classes[i] for i in all_pred],
}).to_csv(PREDICTIONS_PATH, index=False)

# ---------------------------------------------------------------
# 3. Model size
# ---------------------------------------------------------------
size_kb = MODEL_PATH.stat().st_size / 1024
n_params = sum(p.numel() for p in model.parameters())

# ---------------------------------------------------------------
# 4. Single-image inference time (preprocessing and forward pass)
# ---------------------------------------------------------------
paths = test_df["image_path"].sample(n=200, random_state=0).tolist()

prep_ms, forward_ms = [], []
with torch.no_grad():
    for _ in range(10):                               # warm-up, not timed
        model(torch.randn(1, 3, 224, 224))

    for path in paths:
        t0 = time.perf_counter()
        x = image_transform(Image.open(path).convert("RGB")).unsqueeze(0)
        t1 = time.perf_counter()
        model(x)
        t2 = time.perf_counter()
        prep_ms.append((t1 - t0) * 1000)
        forward_ms.append((t2 - t1) * 1000)

# ---------------------------------------------------------------
# 5. Report
# ---------------------------------------------------------------
print("\n========== MOBILENETV3-SMALL: TEST RESULTS ==========")
print(f"Test accuracy:   {test_acc:.4f}")
print(f"Test macro-F1:   {test_f1:.4f}")
print(f"Model file size: {size_kb:.0f} KB | parameters: {n_params:,}")
print(
    f"Image loading + preprocessing: mean {np.mean(prep_ms):.1f} ms | median {np.median(prep_ms):.1f} ms")
print(
    f"Model forward pass (1 image):  mean {np.mean(forward_ms):.1f} ms | median {np.median(forward_ms):.1f} ms")
print(
    f"Total per image:               mean {np.mean(prep_ms) + np.mean(forward_ms):.1f} ms")
print(f"\nPredictions saved to: {PREDICTIONS_PATH}")
print("EVALUATION FINISHED")
