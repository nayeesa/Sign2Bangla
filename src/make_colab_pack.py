"""
make_colab_pack.py
Builds the upload pack for Google Colab:
  colab_pack/images/            all alphabet images, resized to 224 x 224 (same resize as the pipeline)
  colab_pack/colab_manifest.csv image_file, user, sample_number, label, split
  colab_pack/landmarks_colab.csv  our MediaPipe landmarks, keyed by image_file
  colab_pack/models/, results/, scripts/   checkpoints, result files and copies of the scripts
and zips everything into colab_pack.zip.

The train/validation/test split is copied from the existing manifest, never re-created.

Usage (from ~/Sign2Bangla):
    python src/make_colab_pack.py --limit 200   # quick test: 200 images, separate folder
    python src/make_colab_pack.py               # full pack (about 10 minutes)
"""

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms

# ---------------------------------------------------------------
# 1. Options and paths
# ---------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None,
                    help="only pack this many random images (quick test)")
args = parser.parse_args()

PROJECT_DIR = Path.home() / "Sign2Bangla"
MANIFEST_PATH = PROJECT_DIR / "dataset/processed/alphabet_manifest_split.csv"
LANDMARKS_PATH = PROJECT_DIR / "dataset/processed/mediapipe_landmarks.csv"
PACK_DIR = PROJECT_DIR / \
    ("colab_pack_quicktest" if args.limit else "colab_pack")

for sub in ["images", "models", "results", "scripts"]:
    (PACK_DIR / sub).mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------
# 2. Manifest: new short image names, short signer names, same split
# ---------------------------------------------------------------
manifest = pd.read_csv(
    MANIFEST_PATH,
    usecols=["image_path", "signer_id", "sample_number", "label", "split"],
)
manifest["image_file"] = [f"images/{i:05d}.jpg" for i in range(len(manifest))]
manifest["user"] = manifest["signer_id"].str.split(" - ").str[0]

if args.limit:
    manifest = manifest.sample(n=args.limit, random_state=0)

total = len(manifest)
print(f"Images to pack: {total}")

# ---------------------------------------------------------------
# 3. Resize and save the images (same resize as prepare_images.py)
# ---------------------------------------------------------------
resize = transforms.Resize((224, 224))
start = time.time()

for n, (_, row) in enumerate(manifest.iterrows(), start=1):
    image = Image.open(row["image_path"]).convert("RGB")
    resize(image).save(PACK_DIR / row["image_file"], quality=95, subsampling=0)

    if n % 2000 == 0 or n == total:
        elapsed = time.time() - start
        eta = elapsed / n * (total - n)
        print(
            f"  {n}/{total} images | elapsed {elapsed / 60:.1f} min | about {eta / 60:.1f} min left")

# ---------------------------------------------------------------
# 4. Check how much the JPEG saving changed the pixels
# ---------------------------------------------------------------
check = manifest.sample(n=min(20, total), random_state=1)
differences = []
for _, row in check.iterrows():
    original = np.asarray(
        resize(Image.open(row["image_path"]).convert("RGB")), dtype=np.float64)
    saved = np.asarray(Image.open(
        PACK_DIR / row["image_file"]).convert("RGB"), dtype=np.float64)
    differences.append(np.abs(original - saved).mean())
print(
    f"\nMean pixel difference caused by JPEG saving (0-255 scale, 20 images): {np.mean(differences):.2f}")

# ---------------------------------------------------------------
# 5. Save the manifest and the landmark table (matched by image_file)
# ---------------------------------------------------------------
manifest[["image_file", "user", "sample_number", "label", "split"]].to_csv(
    PACK_DIR / "colab_manifest.csv", index=False)

landmarks = pd.read_csv(LANDMARKS_PATH)
path_to_file = dict(zip(manifest["image_path"], manifest["image_file"]))
landmarks["image_file"] = landmarks["image_path"].map(path_to_file)

unmatched = int(landmarks["image_file"].isna().sum())
if args.limit is None:
    print(f"Landmark rows without a matching image: {unmatched} (should be 0)")

landmarks = landmarks.dropna(subset=["image_file"])
landmarks["user"] = landmarks["signer_id"].str.split(" - ").str[0]
landmarks = landmarks.drop(columns=["image_path", "signer_id"])
landmarks.to_csv(PACK_DIR / "landmarks_colab.csv", index=False)
print(f"Landmark rows saved: {len(landmarks)}")

# ---------------------------------------------------------------
# 6. Copy checkpoints, result files and the scripts
# ---------------------------------------------------------------
to_copy = {
    "models": ["models/mobilenet_best.pth", "models/mobilenet_aug_best.pth"],
    "results": ["results/mobilenet_history.csv", "results/mobilenet_aug_history.csv",
                "results/mobilenet_test_predictions.csv", "results/svm_test_predictions.csv",
                "results/svm_rot_test_predictions.csv"],
}
for sub, names in to_copy.items():
    for name in names:
        source = PROJECT_DIR / name
        if source.exists():
            shutil.copy2(source, PACK_DIR / sub / source.name)
        else:
            print(f"  (missing, not copied: {name})")

for script in sorted((PROJECT_DIR / "src").glob("*.py")):
    shutil.copy2(script, PACK_DIR / "scripts" / script.name)

# ---------------------------------------------------------------
# 7. Zip the pack
# ---------------------------------------------------------------
zip_path = Path(shutil.make_archive(str(PACK_DIR), "zip",
                root_dir=PACK_DIR.parent, base_dir=PACK_DIR.name))
print(f"\nPack folder: {PACK_DIR}")
print(
    f"Zip file:    {zip_path} ({zip_path.stat().st_size / 1024 / 1024:.0f} MB)")
print("PACK FINISHED")
