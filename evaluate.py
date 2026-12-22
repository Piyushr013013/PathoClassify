
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

# Configuration
BATCH_SIZE = 256
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class_names = [
    "adipose", "background", "debris", "lymphocytes",
    "mucus", "smooth muscle", "normal colon mucosa",
    "cancer-associated stroma",
    "colorectal adenocarcinoma epithelium"
]

# Load test data
data = np.load("data/pathmnist_processed.npz")

X_test = torch.from_numpy(data["X_test"]).permute(0, 3, 1, 2).contiguous()
y_test = torch.from_numpy(data["y_test"]).long()

test_loader = DataLoader(
    TensorDataset(X_test, y_test),
    batch_size=BATCH_SIZE,
    shuffle=False
)

# CNN architecture (must match train.py)
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d(1)
        )

        self.classifier = nn.Linear(64, 9)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

# Load model
model = CNN().to(device)
model.load_state_dict(
    torch.load("results/best_model.pth", map_location=device, weights_only=True)
)
model.eval()

# Predictions
predictions, actual = [], []

with torch.no_grad():
    for X, y in test_loader:
        outputs = model(X.to(device))
        predictions.extend(outputs.argmax(1).cpu().numpy())
        actual.extend(y.numpy())

# Metrics
print("Accuracy:", accuracy_score(actual, predictions))
print("Macro F1:", f1_score(actual, predictions, average="macro"))

report = classification_report(
    actual,
    predictions,
    labels=np.arange(9),
    target_names=class_names,
    digits=4,
    zero_division=0
)

print("\nClassification Report:\n", report)

with open("results/classification_report.txt", "w") as f:
    f.write(report)

# Confusion matrix
cm = confusion_matrix(actual, predictions, labels=np.arange(9))

fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(cm, interpolation="nearest")
fig.colorbar(im, ax=ax)

ax.set(
    xticks=np.arange(9),
    yticks=np.arange(9),
    xticklabels=class_names,
    yticklabels=class_names,
    xlabel="Predicted",
    ylabel="Actual",
    title="PathMNIST Confusion Matrix"
)

plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=300)
plt.show()
