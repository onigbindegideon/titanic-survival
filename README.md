# Titanic Survival Prediction (End-to-End ML Pipeline)

An end-to-end machine learning classification project predicting passenger survival on the Titanic using Scikit-Learn Pipelines, feature engineering, and ensemble learning.

## Project Highlights
- **Exploratory Data Analysis & Outlier Handling:** Capped extreme `Fare` outliers at the 99th percentile (Winsorization) to prevent skewing linear and distance-based models.
- **Feature Engineering:** Extracted passenger `Title` (`Mr`, `Mrs`, `Miss`, `Master`, `Rare`) from `Name`, and created `FamilySize` and `IsAlone` features.
- **Leakage-Free Preprocessing:** Built a `ColumnTransformer` pipeline with `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` fitted strictly on training data.
- **Model Comparison:** Evaluated Logistic Regression, Random Forest, Support Vector Machine (SVM), and Gradient Boosting using 5-Fold Stratified Cross-Validation, followed by a Soft Voting Classifier.

## Model Results

| Model | Train Accuracy | 5-Fold CV Accuracy | Test Accuracy |
| :--- | :---: | :---: | :---: |
| **Random Forest** | 84.53% | 83.40% | **81.46%** |
| **Soft Voting Ensemble (RF + SVM + LR)** | — | — | **81.46%** |
| **Support Vector Machine** | 84.11% | 83.26% | — |
| **Logistic Regression** | 82.28% | 81.85% | — |

## How to Run
1. Clone this repository:
   ```bash
   git clone https://github.com
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `titanic_survival.ipynb` in Jupyter Notebook or VS Code and run all cells.


