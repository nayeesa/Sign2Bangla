# Sign2Bangla

A practical comparison of image-based and hand-landmark-based
methods for static Bangla sign alphabet recognition.

## Project scope
- Static, single-hand Bangla sign alphabet recognition.
- 37 alphabet classes from the BdSL47 dataset.
- Image-based approach: MobileNetV3-Small.
- Landmark-based approach: MediaPipe Hands and SVM.
- Signer-independent evaluation.

## Repository structure
- `src/`: training, evaluation and diagnostic scripts.
- `app/`: Streamlit demonstration app, if included.
- `results/`: experiment histories, tables and selected predictions.
- `landmark_features.py`: landmark feature transformation.

## Dataset
The BdSL47 dataset is not included in this repository.
Please obtain it from its official source and follow its license
and usage conditions.

## Running the project
The scripts were developed for the project's Google Colab
environment. Review each script's paths and dependencies
before running it.

## Notes
Large datasets, model checkpoints, credentials and temporary
files are intentionally excluded from this repository.
