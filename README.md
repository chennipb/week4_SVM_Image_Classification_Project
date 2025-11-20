SVM Image Classification — Chest X-Ray Pneumonia Detection

This project implements Support Vector Machines (SVMs) for classifying chest X-ray images into Normal and Pneumonia using HOG (Histogram of Oriented Gradients) feature extraction.
It fulfills the requirements of the Week 4 Assignment — SVMs for Image Classification.

Project Structure
SVM_Image_Classification_Project/
│
├── data/
│   └── raw/
│       └── chest_xray/
│           ├── train/
│
├── models/
│   └── best_svm_model.pkl
│
├── src/
│   ├── data_prep.py
│   ├── features.py
│   ├── train_svm.py
│   ├── evaluate.py
│
├── figures/
│
├── README.md
└── requirements.txt

Dataset

Dataset: Chest X-Ray Images (Pneumonia)
Source: Kaggle
Link: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Classes

NORMAL

PNEUMONIA

Notes

Dataset is public, de-identified, and safe for academic use.

The original dataset includes train, test, and val folders.
This project uses train + test.

Installation

To install dependencies without using a virtual environment:

python -m pip install -r requirements.txt

How to Run
Train the SVM
python src/train_svm.py


This will:

Extract HOG features

Perform GridSearchCV

Train Linear, Polynomial, and RBF SVMs

Save the best model to:

models/best_svm_model.pkl

Evaluate the Model
python src/evaluate.py


This script outputs:

Accuracy

Precision, Recall, F1-score

Confusion Matrix (displayed as a plot)

ROC Curve (displayed as a plot)

ROC-AUC score

Methodology
Preprocessing

Convert image to grayscale

Resize to 128 × 128

Extract HOG features

orientations = 9

pixels_per_cell = (8, 8)

cells_per_block = (2, 2)

Standardize features using StandardScaler

Pipeline

A scikit-learn pipeline is used to prevent data leakage:

Resize → HOG → StandardScaler → SVM

SVM Models Trained

Linear SVM

Polynomial SVM (degree 2 and 3)

RBF SVM

Hyperparameter Tuning (GridSearchCV)

C: [0.1, 1, 10]

gamma: [scale, auto, 0.01, 0.1]

degree: [2, 3]

kernels: [linear, poly, rbf]

5-fold stratified CV

Best Model

Best Parameters:

Kernel: rbf
C = 1
gamma = scale


Cross-Validation Accuracy:

0.9733


Model saved at:

models/best_svm_model.pkl

Final Test Results
Classification Report
Class	Precision	Recall	F1-score
Normal	0.95	0.98	0.96
Pneumonia	0.99	0.98	0.99

Overall Accuracy: 98%

Confusion Matrix
[[262   6]
 [ 14 762]]

ROC-AUC Score
0.9972

Interpretation

HOG features capture structural lung patterns and help distinguish pneumonia-related abnormalities.

The RBF kernel performs best due to its ability to model nonlinear decision boundaries.

The model produces strong results with minimal false negatives, an important factor in healthcare diagnostics.

Classical ML (HOG + SVM) performs well even without deep learning.

Responsible Modeling & Limitations

No PHI or sensitive data used; dataset is public.

Pipeline ensures no data leakage.

The task is binary classification; real-world radiology is more complex.

HOG + SVM does not capture spatial context as effectively as CNNs.

Dataset may not represent real-world patient diversity.