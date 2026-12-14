
import pandas as pd
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# Project paths
PROJECT_DIR = Path.home() / "Sign2Bangla"
MANIFEST_PATH = PROJECT_DIR / "dataset/processed/alphabet_manifest_split.csv"


# Image settings
IMAGE_SIZE = 224
BATCH_SIZE = 16


# Image preprocessing
image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Load dataset information
df = pd.read_csv(MANIFEST_PATH)

# Convert class labels into consecutive numbers
classes = sorted(df["label"].unique())
label_to_index = {label: index for index, label in enumerate(classes)}

df["class_index"] = df["label"].map(label_to_index)


# Custom image dataset
class BanglaSignDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image_path = row["image_path"]
        label = int(row["class_index"])

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# Separate the three datasets
train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "validation"]
test_df = df[df["split"] == "test"]


# Create datasets
train_dataset = BanglaSignDataset(train_df, image_transform)
val_dataset = BanglaSignDataset(val_df, image_transform)
test_dataset = BanglaSignDataset(test_df, image_transform)


# Create data loaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# Check one batch
images, labels = next(iter(train_loader))

print("IMAGE PIPELINE READY")
print("Number of classes:", len(classes))
print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Testing samples:", len(test_dataset))
print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)
print("First 10 labels:", labels[:10].tolist())
