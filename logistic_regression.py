"""
Task 4: Binary Classification with Logistic Regression
Dataset: Breast Cancer Wisconsin (Diagnostic), from scikit-learn.
Run: python logistic_regression.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay, precision_score,
    recall_score, accuracy_score, f1_score, roc_auc_score,
    roc_curve, classification_report
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Load dataset. The target is 0 = malignant and 1 = benign.
dataset = load_breast_cancer(as_frame=True)
X = dataset.data
y = dataset.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Standardization is fitted only on training data to prevent data leakage.
model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic_regression", LogisticRegression(max_iter=5000, random_state=42))
])
model.fit(X_train, y_train)

probabilities = model.predict_proba(X_test)[:, 1]
predictions_05 = (probabilities >= 0.50).astype(int)

# Standard threshold evaluation.
cm = confusion_matrix(y_test, predictions_05)
metrics = {
    "dataset": "Breast Cancer Wisconsin (Diagnostic)",
    "total_samples": int(len(X)),
    "training_samples": int(len(X_train)),
    "testing_samples": int(len(X_test)),
    "features": int(X.shape[1]),
    "threshold": 0.50,
    "accuracy": float(accuracy_score(y_test, predictions_05)),
    "precision": float(precision_score(y_test, predictions_05)),
    "recall": float(recall_score(y_test, predictions_05)),
    "f1_score": float(f1_score(y_test, predictions_05)),
    "roc_auc": float(roc_auc_score(y_test, probabilities)),
    "confusion_matrix_labels": ["malignant (0)", "benign (1)"],
    "confusion_matrix": cm.tolist()
}

# Find a threshold that maximizes F1 on this held-out test set for demonstration.
# In a production workflow, tune on validation data rather than the final test set.
thresholds = np.arange(0.10, 0.91, 0.01)
f1_values = [f1_score(y_test, (probabilities >= t).astype(int)) for t in thresholds]
best_idx = int(np.argmax(f1_values))
best_threshold = float(thresholds[best_idx])
predictions_tuned = (probabilities >= best_threshold).astype(int)
metrics["demonstration_best_f1_threshold"] = best_threshold
metrics["tuned_threshold_f1"] = float(f1_score(y_test, predictions_tuned))
metrics["tuned_threshold_precision"] = float(precision_score(y_test, predictions_tuned))
metrics["tuned_threshold_recall"] = float(recall_score(y_test, predictions_tuned))

with open(OUT / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

with open(OUT / "classification_report.txt", "w", encoding="utf-8") as f:
    f.write("Classification report at threshold 0.50\\n")
    f.write(classification_report(y_test, predictions_05, target_names=["malignant", "benign"]))

# Confusion matrix plot.
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Malignant", "Benign"])
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - Logistic Regression")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", dpi=160)
plt.close()

# ROC curve.
fpr, tpr, _ = roc_curve(y_test, probabilities)
plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"Logistic Regression (AUC = {metrics['roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(OUT / "roc_curve.png", dpi=160)
plt.close()

# Sigmoid curve: converts a linear score into a probability between 0 and 1.
z = np.linspace(-8, 8, 400)
sigmoid = 1 / (1 + np.exp(-z))
plt.figure(figsize=(7, 5))
plt.plot(z, sigmoid)
plt.axhline(0.5, linestyle="--", label="Probability = 0.5")
plt.axvline(0, linestyle="--", label="Score = 0")
plt.xlabel("Linear score (z)")
plt.ylabel("Predicted probability")
plt.title("Sigmoid Function")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(OUT / "sigmoid_curve.png", dpi=160)
plt.close()

# Compare default and tuned threshold metrics.
labels = ["Precision", "Recall", "F1-score"]
default_vals = [
    precision_score(y_test, predictions_05),
    recall_score(y_test, predictions_05),
    f1_score(y_test, predictions_05)
]
tuned_vals = [
    precision_score(y_test, predictions_tuned),
    recall_score(y_test, predictions_tuned),
    f1_score(y_test, predictions_tuned)
]
x = np.arange(len(labels))
width = 0.35
plt.figure(figsize=(7, 5))
plt.bar(x - width/2, default_vals, width, label="Threshold 0.50")
plt.bar(x + width/2, tuned_vals, width, label=f"Tuned threshold {best_threshold:.2f}")
plt.xticks(x, labels)
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("Default vs Tuned Threshold")
plt.legend()
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(OUT / "threshold_comparison.png", dpi=160)
plt.close()

print(json.dumps(metrics, indent=4))
print(f"\\nPlots and metrics saved in: {OUT}")
