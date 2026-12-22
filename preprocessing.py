
import numpy as np
import pandas as pd

from pathlib import Path
from medmnist import PathMNIST
from sklearn.preprocessing import StandardScaler


# Configuration
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]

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


# Load dataset
print("Loading PathMNIST...")

datasets = {
    split: PathMNIST(split=split, download=True)
    for split in SPLITS
}


# Extract images and labels
X = {
    split: dataset.imgs.astype(np.float32) / 255.0
    for split, dataset in datasets.items()
}

y = {
    split: dataset.labels.flatten().astype(np.int64)
    for split, dataset in datasets.items()
}


# Standardize RGB channels using training statistics
print("Standardizing images...")

scaler = StandardScaler()

X["train"] = scaler.fit_transform(
    X["train"].reshape(-1, 3)
).reshape(X["train"].shape).astype(np.float32)

for split in ["val", "test"]:
    X[split] = scaler.transform(
        X[split].reshape(-1, 3)
    ).reshape(X[split].shape).astype(np.float32)


# Inspect class distribution
print("\nTraining class distribution:")

print(
    pd.Series(
        [CLASS_NAMES[i] for i in y["train"]]
    ).value_counts()
)


# Validate data
for split in SPLITS:
    assert X[split].shape[1:] == (28, 28, 3)
    assert len(X[split]) == len(y[split])
    assert np.isfinite(X[split]).all()
    assert y[split].min() >= 0
    assert y[split].max() < len(CLASS_NAMES)

    print(f"{split}: {X[split].shape}, {y[split].shape}")


# Save processed data
output_path = DATA_DIR / "pathmnist_processed.npz"

np.savez_compressed(
    output_path,
    **{f"X_{s}": X[s] for s in SPLITS},
    **{f"y_{s}": y[s] for s in SPLITS},
    mean=scaler.mean_,
    std=scaler.scale_,
    class_names=np.array(CLASS_NAMES)
)

print(f"\nPreprocessing complete. Saved to: {output_path}")
