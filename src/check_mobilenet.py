
import torch
import torch.nn as nn

from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)


# Number of Bangla sign classes
NUM_CLASSES = 37


# Load MobileNetV3-Small with pretrained ImageNet weights
weights = MobileNet_V3_Small_Weights.DEFAULT

model = mobilenet_v3_small(weights=weights)


# Get the number of inputs to the final classification layer
input_features = model.classifier[3].in_features


# Replace the original classifier with a 37-class classifier
model.classifier[3] = nn.Linear(
    input_features,
    NUM_CLASSES
)


# Check the model
print("MOBILENETV3-SMALL READY")
print("Model:", "MobileNetV3-Small")
print("Pretrained weights:", "ImageNet")
print("Number of input features:", input_features)
print("Number of output classes:", NUM_CLASSES)


# Test the model with one batch of dummy images
dummy_images = torch.randn(2, 3, 224, 224)

with torch.no_grad():
    outputs = model(dummy_images)

print("Input shape:", dummy_images.shape)
print("Output shape:", outputs.shape)
print("Model loaded successfully!")
