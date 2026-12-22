
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset


# Configuration
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "pathmnist_processed.npz"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = RESULTS_DIR / "best_model.pth"

BATCH_SIZE = 256
EPOCHS = 20
LEARNING_RATE = 0.001
NUM_CLASSES = 9

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# Load processed data
if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Processed dataset not found. Run preprocessing.py first."
    )

data = np.load(DATA_PATH)

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]


# Create DataLoaders
def make_loader(X, y, shuffle=False):

    images = torch.from_numpy(X).permute(0, 3, 1, 2).contiguous()
    labels = torch.from_numpy(y).long()

    dataset = TensorDataset(images, labels)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        pin_memory=(device.type == "cuda")
    )


train_loader = make_loader(X_train, y_train, shuffle=True)
val_loader = make_loader(X_val, y_val)


# CNN architecture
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


model = CNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# Training
best_val_f1 = -1.0

print("\nStarting training...")

for epoch in range(EPOCHS):

    model.train()
    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    average_loss = running_loss / len(train_loader)


    # Validation
    model.eval()

    predictions = []
    actual = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device, non_blocking=True)

            outputs = model(images)

            predictions.extend(
                outputs.argmax(dim=1).cpu().numpy()
            )

            actual.extend(labels.numpy())

    val_f1 = f1_score(
        actual,
        predictions,
        average="macro"
    )

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {average_loss:.4f} | "
        f"Validation Macro F1: {val_f1:.4f}"
    )


    # Save best checkpoint
    if val_f1 > best_val_f1:

        best_val_f1 = val_f1

        torch.save(
            model.state_dict(),
            CHECKPOINT_PATH
        )

        print("Best checkpoint saved.")


print("\nTraining complete.")
print("Best validation Macro F1:", best_val_f1)
print("Checkpoint:", CHECKPOINT_PATH)
