"""
train_mobilenet.py
Trains MobileNetV3-Small (ImageNet pretrained) on the 37 Bangla sign classes.

Stage 1: the pretrained feature extractor is FROZEN. Only the classifier
(the final layers) is trained. This is fast enough for a CPU.

Uses ONLY the training and validation sets. The test set is not touched.

Usage (from ~/Sign2Bangla):
    python src/train_mobilenet.py --quick      # speed test, a few batches only
    python src/train_mobilenet.py --epochs 3   # real run
"""

import argparse
import csv
import time

import torch
import torch.nn as nn
from torchvision import models

# Reuse the existing, verified image pipeline (same split, same preprocessing)
from prepare_images import train_loader, val_loader, classes, PROJECT_DIR

# ---------------------------------------------------------------
# 1. Command-line options
# ---------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--quick", action="store_true",
                    help="speed test: 20 training batches and 10 validation batches")
args = parser.parse_args()

MAX_TRAIN_BATCHES = 20 if args.quick else None
MAX_VAL_BATCHES = 10 if args.quick else None
EPOCHS = 1 if args.quick else args.epochs

# ---------------------------------------------------------------
# 2. Output locations
# ---------------------------------------------------------------
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / \
    ("mobilenet_quicktest.pth" if args.quick else "mobilenet_best.pth")
HISTORY_PATH = RESULTS_DIR / \
    ("mobilenet_history_quicktest.csv" if args.quick else "mobilenet_history.csv")

# ---------------------------------------------------------------
# 3. Build the model
# ---------------------------------------------------------------
device = torch.device("cpu")

weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
model = models.mobilenet_v3_small(weights=weights)

# Replace the final layer: 1000 ImageNet classes -> 37 Bangla sign classes
model.classifier[3] = nn.Linear(1024, len(classes))

# Freeze the pretrained feature extractor
for param in model.features.parameters():
    param.requires_grad = False

model = model.to(device)

trainable = [p for p in model.parameters() if p.requires_grad]
print(f"\nTrainable parameters: {sum(p.numel() for p in trainable):,}")
print(
    f"Frozen parameters:    {sum(p.numel() for p in model.features.parameters()):,}")

# ---------------------------------------------------------------
# 4. Loss function and optimizer
# ---------------------------------------------------------------
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(trainable, lr=args.lr)


# ---------------------------------------------------------------
# 5. One pass over a dataset (training or validation)
# ---------------------------------------------------------------
def run_epoch(loader, optimizer=None, max_batches=None):
    training = optimizer is not None

    if training:
        model.train()
        # Keep the frozen feature layers in eval mode so their BatchNorm
        # statistics are not changed by our dataset.
        model.features.eval()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    seen = 0
    start = time.time()

    # Gradients are only needed while training
    with torch.set_grad_enabled(training):
        for i, (images, labels) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break

            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            seen += images.size(0)

            if training and (i + 1) % 100 == 0:
                print(f"    batch {i + 1}/{len(loader)}  "
                      f"running acc: {correct / seen:.4f}  "
                      f"elapsed: {time.time() - start:.0f}s")

    return total_loss / seen, correct / seen, time.time() - start


# ---------------------------------------------------------------
# 6. Training loop
# ---------------------------------------------------------------
history = []
best_val_acc = 0.0

print(f"\nStarting training for {EPOCHS} epoch(s)...")
if args.quick:
    print("QUICK MODE: only a few batches, just to measure speed.\n")

for epoch in range(1, EPOCHS + 1):
    print(f"\nEpoch {epoch}/{EPOCHS}")

    train_loss, train_acc, train_time = run_epoch(
        train_loader, optimizer=optimizer, max_batches=MAX_TRAIN_BATCHES)
    val_loss, val_acc, val_time = run_epoch(
        val_loader, optimizer=None, max_batches=MAX_VAL_BATCHES)

    print(
        f"  train loss {train_loss:.4f} | train acc {train_acc:.4f} | {train_time:.0f}s")
    print(
        f"  val   loss {val_loss:.4f} | val   acc {val_acc:.4f} | {val_time:.0f}s")

    history.append({
        "epoch": epoch,
        "train_loss": train_loss, "train_acc": train_acc,
        "val_loss": val_loss, "val_acc": val_acc,
        "epoch_seconds": train_time + val_time,
    })

    # Save the best model according to VALIDATION accuracy
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            "model_state_dict": model.state_dict(),
            "classes": classes,
            "epoch": epoch,
            "val_acc": val_acc,
        }, BEST_MODEL_PATH)
        print(f"  -> new best model saved ({BEST_MODEL_PATH.name})")

# ---------------------------------------------------------------
# 7. Save the training history
# ---------------------------------------------------------------
with open(HISTORY_PATH, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=history[0].keys())
    writer.writeheader()
    writer.writerows(history)

print(f"\nBest validation accuracy: {best_val_acc:.4f}")
print(f"History saved to: {HISTORY_PATH}")
print("TRAINING FINISHED")
