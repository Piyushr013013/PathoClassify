# PathoClassify
Histopathology Image Classification using Pytorch

# PathoClassify
### Deep Learning for Histopathology Image Classification

## Overview

PathoClassify is a deep learning project that uses a convolutional neural network (CNN) to classify histopathological images into nine different tissue categories.

The project uses the PathMNIST dataset from the MedMNIST collection and explores image preprocessing, CNN architecture, model training, and multiclass classification evaluation.

## Dataset

**Dataset:** PathMNIST (MedMNIST)

- Training images: 89,996
- Validation images: 10,004
- Test images: 7,180
- Image dimensions: 28 × 28 × 3
- Number of classes: 9

### Classification Categories

1. Adipose
2. Background
3. Debris
4. Lymphocytes
5. Mucus
6. Smooth muscle
7. Normal colon mucosa
8. Cancer-associated stroma
9. Colorectal adenocarcinoma epithelium

## Methodology

### 1. Data Preprocessing

- Load PathMNIST using MedMNIST.
- Convert image pixel values to floating-point values.
- Standardize RGB channels using statistics calculated from the training set.
- Inspect class distributions and validate data.
- Save processed datasets for model training.

### 2. Model Architecture

A convolutional neural network is implemented using PyTorch.

Architecture:

- Input: 28 × 28 RGB image
- Convolutional layer: 3 → 32 channels
- ReLU activation
- Max pooling
- Convolutional layer: 32 → 64 channels
- ReLU activation
- Max pooling
- Adaptive average pooling
- Fully connected layer: 64 → 9 outputs

### 3. Training

- Loss function: Cross-Entropy Loss
- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 256
- Training epochs: 20
- Model selection: Best validation macro F1

### 4. Evaluation

Model performance is evaluated using:

- Accuracy
- Macro F1 score
- Per-class precision
- Per-class recall
- Confusion matrix

## Results

Results will be added after the final evaluation.

| Metric | Result |
|---|---|
| Test accuracy | TBD |
| Test macro F1 | TBD |

Detailed results and the confusion matrix will be available in the `results/` directory.

## Project Structure

```text
PathoClassify/
├── README.md
├── requirements.txt
├── .gitignore
├── preprocessing.py
├── train.py
├── evaluate.py
└── results/
    ├── classification_report.txt
    └── confusion_matrix.png
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/pathoclassify.git
cd pathoclassify
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the scripts in the following order:

```bash
python preprocessing.py
python train.py
python evaluate.py
```

The dataset will be downloaded automatically during preprocessing.

## Limitations

- PathMNIST images have a relatively low resolution of 28 × 28 pixels.
- Classification performance varies across tissue categories.
- The model is an educational research project and is not intended for clinical diagnosis.

## Technologies

- Python
- NumPy
- pandas
- scikit-learn
- PyTorch
- Matplotlib
- MedMNIST

## Acknowledgments

PathMNIST is part of the MedMNIST dataset collection.

Dataset website: https://medmnist.com/

Please refer to the official MedMNIST publication and documentation when citing the dataset.
