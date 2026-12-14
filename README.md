# ML & Computer Vision Foundations

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A curated collection of clean, modular machine learning and computer vision implementations written in **PyTorch** and **NumPy**, highlighting architectural design from scratch, visual model explainability (**Grad-CAM**), and scikit-learn–compatible estimators.

---

## Highlights

### 1. Deep Vision & Grad-CAM on CIFAR-10 (`vision_cifar10/`)
A systematic comparison of three convolutional paradigms on CIFAR-10 (`45k train / 5k val / 10k test`, with augmentation strictly isolated to the training split):

- **Custom 6-Layer CNN** (`CustomCNN`): VGG-style blocks with BatchNorm, Dropout, and `ReduceLROnPlateau`.
- **Custom Residual Network from Scratch** (`ResNetCustom`): Implements `ResidualBlock` with projection shortcuts and global average pooling tailored for `32×32` images.
- **Transfer Learning (ResNet-18)**: ImageNet-pretrained backbone fine-tuned with Automatic Mixed Precision (`autocast` + `GradScaler`) and `OneCycleLR`.
- **Native PyTorch Grad-CAM** (`GradCAM`): Implemented from scratch using PyTorch forward and full-backward hooks with clean lifecycle management (`remove_hooks()`).

#### Experimental Results (CIFAR-10)

| Model | Input Size | Schedule / Training | Best Val Accuracy | Test Accuracy |
| :--- | :---: | :--- | :---: | :---: |
| **Custom CNN** | `32×32` | Adam, 20 epochs | `86.18%` | — |
| **ResNetCustom (from scratch)** | `32×32` | Adam, 15 epochs | `87.38%` | — |
| **ResNet-18 (Transfer Learning)** | `224×224` | SGD + OneCycleLR + AMP, 10 epochs | `96.50%` | **`96.30%`** |

<p align="center">
  <img src="assets/custom_cnn_curves.png" alt="Custom CNN Training Curves" width="49%"/>
  <img src="assets/resnet_custom_curves.png" alt="Custom ResNet Training Curves" width="49%"/>
</p>

<p align="center">
  <img src="assets/gradcam_cat.png" alt="Grad-CAM Explainability Heatmap on CIFAR-10" width="520"/>
</p>

---

### 2. From-Scratch Estimators in NumPy (`from_scratch/`)
Clean, vectorized implementations adhering to the `scikit-learn` Estimator API (`BaseEstimator`, `ClassifierMixin`):

- **`KNNClassifier`** (`from_scratch/knn.py`): Vectorized pairwise Euclidean and Manhattan distance computation with uniform and inverse-distance weighted voting; drop-in compatible with `GridSearchCV` and `Pipeline`.
- **`WeightedLogisticRegression`** (`from_scratch/logistic_regression.py`): Numerically stable batch Gradient Descent with class-weighted binary cross-entropy (`class_weight="balanced"` or custom dictionary) and optional L2 regularization.

#### Parity Verification vs. scikit-learn (`python -m from_scratch.benchmark`)

| Benchmark | Custom NumPy Implementation | scikit-learn Baseline |
| :--- | :---: | :---: |
| **KNN on Iris (5-fold GridSearchCV)** | `97.37%` Test Acc | `97.37%` Test Acc |
| **Balanced Logistic Regression (Imbalanced 85/15)** | `71.00%` Acc / `0.6255` Macro-F1 | `71.00%` Acc / `0.6255` Macro-F1 |

---

## Project Structure

```text
ml-cv-foundations/
├── assets/
│   ├── custom_cnn_curves.png        # Custom CNN loss & accuracy curves
│   ├── resnet_custom_curves.png     # Custom ResNet loss & accuracy curves
│   └── gradcam_cat.png              # Grad-CAM heatmap overlay on CIFAR-10
├── vision_cifar10/
│   ├── __init__.py
│   ├── models.py                    # CustomCNN, ResidualBlock, ResNetCustom, ResNet-18
│   ├── gradcam.py                   # Native PyTorch Grad-CAM via hooks
│   └── train.py                     # CLI training, AMP, & Grad-CAM export
├── from_scratch/
│   ├── __init__.py
│   ├── knn.py                       # Vectorized NumPy KNN (GridSearchCV-compatible)
│   ├── logistic_regression.py       # Class-weighted Logistic Regression (NumPy)
│   └── benchmark.py                 # Benchmarks vs scikit-learn baselines
├── tests/
│   └── test_all.py                  # Unit tests for all modules
├── requirements.txt
└── LICENSE
```

---

## Quick Start

```bash
git clone https://github.com/BornaMaherani/ml-cv-foundations.git
cd ml-cv-foundations
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run From-Scratch Benchmarks
```bash
python -m from_scratch.benchmark
```

### Train CIFAR-10 Models & Export Grad-CAM
```bash
# Train custom ResNet from scratch
python -m vision_cifar10.train --model resnet_custom --epochs 15 --save-gradcam outputs/gradcam_resnet.png

# Fine-tune ResNet-18 with mixed precision (CUDA)
python -m vision_cifar10.train --model resnet18 --epochs 10 --batch-size 32 --amp --save-gradcam outputs/gradcam_resnet18.png
```

### Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

---

## License

This project is released under the [MIT License](LICENSE).
