
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score
from pathlib import Path

# Configuration
BATCH_SIZE = 256
EPOCHS = 20
LR = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Path("results").mkdir(exist_ok=True)

# Load data
data = np.load("data/pathmnist_processed.npz")

def make_loader(X, y, shuffle=False):
    X = torch.from_numpy(X).permute(0, 3, 1, 2).contiguous()
    y = torch.from_numpy(y).long()
    return DataLoader(
        TensorDataset(X, y),
        batch_size=BATCH_SIZE,
        shuffle=shuffle
    )

train_loader = make_loader(data["X_train"], data["y_train"], True)
val_loader = make_loader(data["X_val"], data["y_val"])

# CNN architecture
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

model = CNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

best_f1 = 0.0

# Training
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for X, y in train_loader:
        X, y = X.to(device), y.to(device)

        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # Validation
    model.eval()
    predictions, actual = [], []

    with torch.no_grad():
        for X, y in val_loader:
            outputs = model(X.to(device))
            predictions.extend(outputs.argmax(1).cpu().numpy())
            actual.extend(y.numpy())

    val_f1 = f1_score(actual, predictions, average="macro")

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"Loss: {total_loss/len(train_loader):.4f} | "
        f"Val Macro F1: {val_f1:.4f}"
    )

    if val_f1 > best_f1:
        best_f1 = val_f1
        torch.save(model.state_dict(), "results/best_model.pth")

print("Training complete. Best validation F1:", best_f1)
