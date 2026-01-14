# INF264 Project 2 — SVC and Random Forests

## Overview
This project compares Support Vector Classifier (SVC) and Random Forest on the provided digit/letter image dataset using fair model selection and a held-out test set. We also explore PCA to reduce dimensionality and observe its effect on training time and performance.

## Dataset
- Files: `dataset.npz` (required), `dataset_corrupted.npz` (Problem 3)
- Located in the same folder as the notebook

## Models and Setup
- SVC inside a Pipeline with `StandardScaler` (scale-sensitive)
- RandomForestClassifier (tree-based; no scaling required)
- Baseline: `DummyClassifier`
- PCA (optional experiments) with standardized features

## Reproducible Model Selection
- Split: Stratified train/test with `random_state=42` (train_size=0.8)
- CV: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- Search: `GridSearchCV(scoring='f1_macro', n_jobs=-1)`
- SVC grid: `C = {0.1, 1}`, `kernel = {rbf, linear, poly}`, `gamma = 'scale'`
- RF grid: `n_estimators = {100, 200}`, `max_depth = {None, 10, 20}`, `min_samples_split = {2, 5, 10}`

## How to Run
1) Open `ClassifiersFinal.ipynb` and run cells top-to-bottom.
2) Ensure `dataset.npz` (and `dataset_corrupted.npz` for Problem 3) are in the same folder.
3) Optional environment (PowerShell):
   - `python -m venv .venv`
   - `.\.venv\Scripts\Activate`
   - `python -m pip install --upgrade pip`
   - `pip install numpy scikit-learn matplotlib jupyter`

## Notes
- PCA tests evaluate k components and report variance retained, accuracy, F1, and time.
- Final comparisons include: SVC pipeline vs PCA+SVC, and RandomForest.
- For strict reproducibility, keep seeds and CV settings unchanged.
