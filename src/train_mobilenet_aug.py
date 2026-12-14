"""
train_mobilenet_aug.py
Same as train_mobilenet.py, but the TRAINING images are randomly augmented
(small rotation, shift, zoom, color changes) to reduce overfitting to the
training signers.

Validation images are NOT augmented. The test set is not used.

Usage (from ~/Sign2Bangla):
    python src/train_mobilenet_aug.py --quick
    python src/train_mobilenet_aug.py --epochs 4
"""

import argparse
import csv
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

# Reuse the existing pipeline: same data frames, same Dataset class
from prepare_images import (
    train_df, val_loader, classes, BanglaSignDataset,
    PROJECT_DIR, IMAGE_SIZE, BATCH_SIZE,
)

# ---------------------------------------------------------------
# 1. Command-line options
# ---------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--quick", action="store_true")
args = parser.parse_args()

MAX_TRAIN_BATCHES = 20 if args.quick else None
MAX_VAL_BATCHES = 10 if args.quick else None
EPOCHS = 1 if args.quick else args.epochs

# ---------------------------------------------------------------
# 2. Augmented training transform (training images only)
# ---------------------------------------------------------------
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomAffine(degrees=15, translate=(
        0.1, 0.1), scale=(0.85, 1.15)),
    transforms.ColorJitter(brightness=0.4, contrast=0.4,
                           saturation=0.4, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

aug_train_dataset = BanglaSignDataset(train_df, train_transform)
aug_train_loader = DataLoader(aug_train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=0)

# ---------------------------------------------------------------
# 3. Output locations (different names, so the baseline is not overwritten)
# ---------------------------------------------------------------
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / \
    ("mobilenet_aug_quicktest.pth" if args.quick else "mobilenet_aug_best.pth")
HISTORY_PATH = RESULTS_DIR / \
    ("mobilenet_aug_history_quicktest.csv" if args.quick else "mobilenet_aug_history.csv")

# ---------------------------------------------------------------
# 4. Build the model (same as before: frozen features, new 37-class layer)
# ---------------------------------------------------------------
device = torch.device("cpu")

weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
model = models.mobilenet_v3_small(weights=weights)
model.classifier[3] = nn.Linear(1024, len(classes))

for param in model.features.parameters():
    param.requires_grad = False

model = model.to(device)
trainable = [p for p in model.parameters() if p.requires_grad]

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(trainable, lr=args.lr)


# ---------------------------------------------------------------
# 5. One pass over a dataset (training or validation)
# ---------------------------------------------------------------
def run_epoch(loader, optimizer=None, max_batches=None):
    training = optimizer is not None

    if training:
        model.train()
        model.features.eval()  # keep frozen layers' BatchNorm unchanged
    else:
        model.eval()

    total_loss, correct, seen = 0.0, 0, 0
    start = time.time()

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

print(f"\nStarting AUGMENTED training for {EPOCHS} epoch(s)...")

for epoch in range(1, EPOCHS + 1):
    print(f"\nEpoch {epoch}/{EPOCHS}")

    train_loss, train_acc, train_time = run_epoch(
        aug_train_loader, optimizer=optimizer, max_batches=MAX_TRAIN_BATCHES)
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

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            "model_state_dict": model.state_dict(),
            "classes": classes,
            "epoch": epoch,
            "val_acc": val_acc,
        }, BEST_MODEL_PATH)
        print(f"  -> new best model saved ({BEST_MODEL_PATH.name})")

with open(HISTORY_PATH, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=history[0].keys())
    writer.writeheader()
    writer.writerows(history)

print(f"\nBest validation accuracy: {best_val_acc:.4f}")
print(f"History saved to: {HISTORY_PATH}")
print("TRAINING FINISHED")
