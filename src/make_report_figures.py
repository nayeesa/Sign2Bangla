"""
make_report_figures.py
Builds the report figures and the comparison table from files that already exist.
Does NOT re-run any model; it reads the saved test predictions.

Outputs go to results/figures/.

Usage (from ~/Sign2Bangla):
    python src/make_report_figures.py
"""

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # draw to files, no window needed

PROJECT_DIR = Path.home() / "Sign2Bangla"
RESULTS = PROJECT_DIR / "results"
FIG = RESULTS / "figures"
FIG.mkdir(exist_ok=True)

# ---------------------------------------------------------------
# Numbers measured earlier (from the evaluate_*_test.py outputs)
# ---------------------------------------------------------------
MOBILENET_KB, SVM_KB, MEDIAPIPE_KB = 6209, 6527, 7636
MOBILENET_PREP_MS, MOBILENET_FORWARD_MS = 5.1, 8.4
SVM_LOAD_MS, SVM_EXTRACT_MS, SVM_PREDICT_MS = 2.8, 22.9, 2.2

# ---------------------------------------------------------------
# 1. Load the saved test predictions
# ---------------------------------------------------------------
mob = pd.read_csv(RESULTS / "mobilenet_test_predictions.csv")
svm = pd.read_csv(RESULTS / "svm_test_predictions.csv")
labels = sorted(set(mob["true_label"]) | set(svm["true_label"]))

mob_acc = accuracy_score(mob["true_label"], mob["pred_label"])
mob_f1 = f1_score(mob["true_label"], mob["pred_label"], average="macro")
svm_acc = accuracy_score(svm["true_label"], svm["pred_label"])
svm_f1 = f1_score(svm["true_label"], svm["pred_label"], average="macro")

print(f"Recomputed from saved predictions (should match the earlier results):")
print(f"  MobileNet: accuracy {mob_acc:.4f}, macro-F1 {mob_f1:.4f}")
print(f"  SVM:       accuracy {svm_acc:.4f}, macro-F1 {svm_f1:.4f}\n")


# ---------------------------------------------------------------
# 2. Confusion matrices
# ---------------------------------------------------------------
def plot_confusion(df, title, path):
    cm = confusion_matrix(df["true_label"], df["pred_label"], labels=labels)
    cm = cm / np.maximum(cm.sum(axis=1, keepdims=True),
                         1)       # rows add up to 1

    fig, ax = plt.subplots(figsize=(10, 9))
    image = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7, rotation=90)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046,
                 label="fraction of the true class")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


plot_confusion(mob, "MobileNetV3-Small: confusion matrix (test, User 09)",
               FIG / "confusion_matrix_mobilenet.png")
plot_confusion(svm, "MediaPipe + SVM: confusion matrix (test, User 09)",
               FIG / "confusion_matrix_svm.png")

# ---------------------------------------------------------------
# 3. Training curves for both MobileNet runs
# ---------------------------------------------------------------
base = pd.read_csv(RESULTS / "mobilenet_history.csv")
aug = pd.read_csv(RESULTS / "mobilenet_aug_history.csv")

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(base["epoch"], base["train_acc"], "--o",
        color="tab:blue", label="no augmentation: train")
ax.plot(base["epoch"], base["val_acc"], "-o",
        color="tab:blue", label="no augmentation: validation")
ax.plot(aug["epoch"], aug["train_acc"], "--s",
        color="tab:orange", label="augmentation: train")
ax.plot(aug["epoch"], aug["val_acc"], "-s",
        color="tab:orange", label="augmentation: validation")
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
ax.set_ylim(0, 1)
ax.set_xticks(sorted(set(base["epoch"]) | set(aug["epoch"])))
ax.set_title("MobileNetV3-Small training (frozen features)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "mobilenet_training_curves.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------
# 4. Per-class F1 for both methods
# ---------------------------------------------------------------
mob_class_f1 = f1_score(
    mob["true_label"], mob["pred_label"], labels=labels, average=None)
svm_class_f1 = f1_score(
    svm["true_label"], svm["pred_label"], labels=labels, average=None)

x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.bar(x - 0.2, mob_class_f1, width=0.4, label="MobileNetV3-Small")
ax.bar(x + 0.2, svm_class_f1, width=0.4, label="MediaPipe + SVM")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8)
ax.set_xlabel("Class")
ax.set_ylabel("F1 score")
ax.set_ylim(0, 1.05)
ax.set_title("Per-class F1 on the test set (User 09)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "per_class_f1.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------
# 5. Comparison table
# ---------------------------------------------------------------
table = pd.DataFrame(
    [
        ["Test accuracy", f"{mob_acc * 100:.1f}%", f"{svm_acc * 100:.1f}%"],
        ["Test macro-F1", f"{mob_f1:.3f}", f"{svm_f1:.3f}"],
        ["Validation accuracy (for reference)", "48.4%", "73.4%"],
        ["Model file size (KB)", f"{MOBILENET_KB}", f"{SVM_KB}"],
        ["Size including MediaPipe models (KB)",
         f"{MOBILENET_KB}", f"{SVM_KB + MEDIAPIPE_KB}"],
        ["Image loading / preprocessing (ms)",
         f"{MOBILENET_PREP_MS}", f"{SVM_LOAD_MS}"],
        ["Landmark extraction (ms)", "-", f"{SVM_EXTRACT_MS}"],
        ["Model prediction (ms)",
         f"{MOBILENET_FORWARD_MS}", f"{SVM_PREDICT_MS}"],
        ["Total time per image (ms)",
         f"{MOBILENET_PREP_MS + MOBILENET_FORWARD_MS:.1f}",
         f"{SVM_LOAD_MS + SVM_EXTRACT_MS + SVM_PREDICT_MS:.1f}"],
        ["Landmark detection failure rate (test)", "not applicable", "0.00%"],
    ],
    columns=["Metric", "MobileNetV3-Small", "MediaPipe + SVM"],
)
table.to_csv(FIG / "comparison_table.csv", index=False)
print(table.to_string(index=False))


# ---------------------------------------------------------------
# 6. Weakest classes and most common confusions
# ---------------------------------------------------------------
def describe(name, df, class_f1):
    print(f"\n{name}")
    worst = np.argsort(class_f1)[:5]
    print("  Weakest classes (class: F1): " +
          ", ".join(f"{labels[i]}: {class_f1[i]:.2f}" for i in worst))

    cm = confusion_matrix(df["true_label"], df["pred_label"], labels=labels)
    np.fill_diagonal(cm, 0)
    top = np.argsort(cm, axis=None)[::-1][:5]
    print("  Most common mistakes (true -> predicted: count): " +
          ", ".join(f"{labels[i // len(labels)]} -> {labels[i % len(labels)]}: "
                    f"{cm[i // len(labels), i % len(labels)]}" for i in top))


describe("MobileNetV3-Small", mob, mob_class_f1)
describe("MediaPipe + SVM", svm, svm_class_f1)

print(f"\nFigures saved in: {FIG}")
print("FIGURES FINISHED")
