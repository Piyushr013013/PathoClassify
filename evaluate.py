
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)
from torch.utils.data import DataLoader, TensorDataset


# Configuration
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "pathmnist_processed.npz"
CHECKPOINT_PATH = ROOT / "results" / "best_model.pth"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 256
NUM_CLASSES = 9

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "adipose",
    "background",
    "debris",
    "lymphocytes",
    "mucus",
    "smooth muscle",
    "normal colon mucosa",
    "cancer-associated stroma",
    "colorectal adenocarcinoma epithelium"
]


# Check files
if not DATA_PATH.exists():
    raise FileNotFoundError("Run preprocessing.py first.")

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError("Run train.py first.")


# Load test data
data = np.load(DATA_PATH)

X_test = data["X_test"]
y_test = data["y_test"]

images = torch.from_numpy(X_test).permute(0, 3, 1, 2).contiguous()
labels = torch.from_numpy(y_test).long()

test_loader = DataLoader(
    TensorDataset(images, labels),
    batch_size=BATCH_SIZE,
    shuffle=False,
    pin_memory=(device.type == "cuda")
)


# CNN architecture (must match train.py)
class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d(1)
        )

        self.classifier = nn.Linear(64, NUM_CLASSES)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# Load trained model
model = CNN().to(device)

model.load_state_dict(
    torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )
)

model.eval()


# Generate predictions
predictions = []
actual = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device, non_blocking=True)

        outputs = model(images)

        predictions.extend(
            outputs.argmax(dim=1).cpu().numpy()
        )

        actual.extend(labels.numpy())


# Calculate metrics
accuracy = accuracy_score(actual, predictions)

macro_f1 = f1_score(
    actual,
    predictions,
    average="macro"
)

print("Test Accuracy:", round(accuracy, 4))
print("Test Macro F1:", round(macro_f1, 4))


# Classification report
report = classification_report(
    actual,
    predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=CLASS_NAMES,
    zero_division=0
)

print("\nClassification Report:\n")
print(report)

with open(
    RESULTS_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)


# Confusion matrix
fig, ax = plt.subplots(figsize=(12, 10))

ConfusionMatrixDisplay.from_predictions(
    actual,
    predictions,
    labels=list(range(NUM_CLASSES)),
    display_labels=CLASS_NAMES,
    xticks_rotation=90,
    cmap="Blues",
    ax=ax
)

plt.title("PathMNIST Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Save summary
with open(
    RESULTS_DIR / "results.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(f"Test Accuracy: {accuracy:.4f}\n")
    file.write(f"Test Macro F1: {macro_f1:.4f}\n")

print("\nResults saved to:", RESULTS_DIR)
