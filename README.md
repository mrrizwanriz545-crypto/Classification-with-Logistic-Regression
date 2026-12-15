# Task 4: Classification with Logistic Regression

## Objective
Build a binary classifier using Logistic Regression and evaluate it using a confusion matrix, precision, recall, and ROC-AUC. The project also demonstrates threshold tuning and the sigmoid function.

## Dataset
Breast Cancer Wisconsin (Diagnostic) dataset provided by `scikit-learn`. A CSV copy is included in `data/`. It contains 569 samples and 30 numeric features. The target is encoded as:
- `0` = malignant
- `1` = benign

## Tools
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib

## Project files
- `logistic_regression.py` - complete training and evaluation code
- `data/breast_cancer_wisconsin.csv` - dataset
- `outputs/` - generated metrics, classification report, and plots
- `INTERVIEW_QUESTIONS.md` - answers to the task's interview questions
- `requirements.txt` - required Python packages

## How to run
1. Install Python 3.9 or later.
2. Open a terminal in this repository folder.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run:

   ```bash
   python logistic_regression.py
   ```

The script trains the model, prints evaluation metrics, and saves plots and results in `outputs/`.

## Workflow
1. Load the Breast Cancer Wisconsin dataset.
2. Split data into 80% training and 20% testing using stratification.
3. Standardize features using a pipeline. The scaler is fitted only on training data to avoid data leakage.
4. Train a Logistic Regression classifier.
5. Evaluate at the default 0.50 probability threshold.
6. Plot the confusion matrix, ROC curve, and sigmoid function.
7. Demonstrate how changing the decision threshold affects precision, recall, and F1-score.

## Threshold note
The script calculates a threshold that maximizes F1 on the held-out test set only to demonstrate threshold effects. For a rigorous final evaluation, choose the threshold using a separate validation set or cross-validation, then evaluate once on untouched test data.

## Results
See `outputs/metrics.json` and `outputs/classification_report.txt` for the exact results produced by the script. Results may vary slightly with package versions.

## Learning outcomes
Binary classification, feature standardization, Logistic Regression, confusion matrix, precision, recall, ROC-AUC, threshold selection, and the sigmoid function.
