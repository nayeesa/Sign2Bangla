# Sign2Bangla

### A Practical Comparison of Image-Based and Hand-Landmark-Based Bangla Sign Recognition

Sign2Bangla compares two approaches for static Bangla sign alphabet recognition.

## Project Overview

The project focuses on recognizing 37 Bangla sign alphabet classes
using single-hand images.

Two approaches are compared:

1. Image-based recognition using MobileNetV3-Small.
2. Hand-landmark-based recognition using MediaPipe Hands and SVM.

## Dataset

- Dataset: BdSL47
- Selected classes: 37 Bangla alphabets
- Images: 36,996
- Participants: 10 signers
- Evaluation: Signer-independent split

The dataset itself is not included in this repository.

## Methodology

### Image-Based Approach
- MobileNetV3-Small
- ImageNet pretrained weights
- Fine-tuning for 37 classes

### Landmark-Based Approach
- MediaPipe Hands
- 21 hand landmarks
- 63 landmark coordinates
- Landmark normalization
- StandardScaler and RBF SVM

## Test Results

| Metric | Original MobileNet | Fine-tuned MobileNet | MediaPipe + SVM |
|---|---:|---:|---:|
| Test Accuracy | 56.92% | 61.16% | 75.08% |
| Test Macro-F1 | 0.5533 | 0.5854 | 0.7330 |

Note: SVM metrics are calculated on detected test samples.
MobileNet metrics use all test images.

## Research Figures

### Model Comparison
![Model Comparison](figures/model_comparison.png)

### MobileNet Training Curves
![Training Curves](figures/mobilenet_training_curves.png)

### MobileNet Confusion Matrix
![MobileNet Confusion Matrix](figures/confusion_matrix_mobilenet.png)

### SVM Confusion Matrix
![SVM Confusion Matrix](figures/confusion_matrix_svm.png)

### Per-Class F1
![Per-Class F1](figures/per_class_f1.png)

## Repository Structure

- `app/` - Demonstration application
- `src/` - Training and evaluation scripts
- `notebooks/` - Implementation notebook
- `results/` - Experimental results
- `figures/` - Research visualizations
- `landmark_features.py` - Landmark transformation

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## Important Notes

- This project recognizes static signs only.
- It does not perform continuous sign-language translation.
- Dataset files and trained checkpoints are excluded.
- Review dataset licensing before obtaining or using it.

## Future Work

- Improve recognition of difficult classes.
- Evaluate with additional signers.
- Optimize model size and inference time.
- Develop a more robust real-time demonstration.

## Authors

Sign2Bangla Research Project
