{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "20ba29af-db8d-4b5f-9094-77c8ad9b53ca",
   "metadata": {},
   "source": [
    "# Titanic Survival Prediction (End-to-End ML Pipeline)\n",
    "\n",
    "An end-to-end machine learning classification project predicting passenger survival on the Titanic using Scikit-Learn Pipelines, feature engineering, and ensemble learning.\n",
    "\n",
    "## Project Highlights\n",
    "- **Exploratory Data Analysis & Outlier Handling:** Capped extreme `Fare` outliers at the 99th percentile (Winsorization) to prevent skewing linear and distance-based models.\n",
    "- **Feature Engineering:** Extracted passenger `Title` (`Mr`, `Mrs`, `Miss`, `Master`, `Rare`) from `Name`, and created `FamilySize` and `IsAlone` features.\n",
    "- **Leakage-Free Preprocessing:** Built a `ColumnTransformer` pipeline with `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` fitted strictly on training data.\n",
    "- **Model Comparison:** Evaluated Logistic Regression, Random Forest, Support Vector Machine (SVM), and Gradient Boosting using 5-Fold Stratified Cross-Validation, followed by a Soft Voting Classifier.\n",
    "\n",
    "## Model Results\n",
    "\n",
    "| Model | Train Accuracy | 5-Fold CV Accuracy | Test Accuracy |\n",
    "| :--- | :---: | :---: | :---: |\n",
    "| **Random Forest** | 84.53% | 83.40% | **81.46%** |\n",
    "| **Soft Voting Ensemble (RF + SVM + LR)** | — | — | **81.46%** |\n",
    "| **Support Vector Machine** | 84.11% | 83.26% | — |\n",
    "| **Logistic Regression** | 82.28% | 81.85% | — |\n",
    "\n",
    "## How to Run\n",
    "1. Clone this repository:\n",
    "   ```bash\n",
    "   git clone https://github.com\n",
    "   ```\n",
    "2. Install dependencies:\n",
    "   ```bash\n",
    "   pip install -r requirements.txt\n",
    "   ```\n",
    "3. Open `titanic_survival.ipynb` in Jupyter Notebook or VS Code and run all cells.\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "878b4e82-a258-476e-a509-433220ce07a2",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.14.6"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
