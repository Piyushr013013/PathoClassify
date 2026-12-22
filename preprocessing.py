
import numpy as np
import pandas as pd
from medmnist import PathMNIST
from sklearn.preprocessing import StandardScaler
from collections import Counter
from pathlib import Path

Path("data").mkdir(exist_ok=True)

class_names = [
    "adipose", "background", "debris", "lymphocytes",
    "mucus", "smooth muscle", "normal colon mucosa",
    "cancer-associated stroma",
    "colorectal adenocarcinoma epithelium"
]

# Load dataset
datasets = {
    split: PathMNIST(split=split, download=True)
    for split in ["train", "val", "test"]
}

# Extract images and labels
X = {s: d.imgs.astype(np.float32) / 255.0 for s, d in datasets.items()}
y = {s: d.labels.flatten().astype(np.int64) for s, d in datasets.items()}

# Standardize RGB channels
scaler = StandardScaler()
X["train"] = scaler.fit_transform(X["train"].reshape(-1, 3)).reshape(X["train"].shape)

for split in ["val", "test"]:
    X[split] = scaler.transform(
        X[split].reshape(-1, 3)
    ).reshape(X[split].shape)

# Class distribution
print("Training class distribution:")
print(pd.Series(
    [class_names[i] for i in y["train"]]
).value_counts())

# Verify and display shapes
for split in datasets:
    print(f"{split}: {X[split].shape}, {y[split].shape}")
    assert np.isfinite(X[split]).all()

# Save processed data
np.savez_compressed(
    "data/pathmnist_processed.npz",
    **{f"X_{s}": X[s] for s in X},
    **{f"y_{s}": y[s] for s in y},
    mean=scaler.mean_,
    std=scaler.scale_,
    class_names=np.array(class_names)
)
