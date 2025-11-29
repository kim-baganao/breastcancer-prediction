# train_classification.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, log_loss, confusion_matrix,
    classification_report, roc_auc_score
)
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict
import pickle
import os

def compute_metrics(csv_path: str = "data.csv"):
    """Compute Model A (K-Fold) and Model B (LOO) metrics on the dataset and return results.

    Returns a tuple: (resultsA, resultsB, selected_model)
    """
    # Load CSV
    df = pd.read_csv(csv_path)

    # Drop unnecessary columns
    df = df.drop(columns=["id"], errors="ignore")
    df = df.drop(columns=["Unnamed: 32"], errors="ignore")

    # Encode target
    le = LabelEncoder()
    df["diagnosis_enc"] = le.fit_transform(df["diagnosis"])

    X = df.drop(columns=["diagnosis", "diagnosis_enc"])
    y = df["diagnosis_enc"]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --------------------------
    # MODEL A — K-FOLD CV
    # --------------------------
    modelA = LogisticRegression(max_iter=1000, solver="liblinear")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    y_pred_proba_A = cross_val_predict(modelA, X_scaled, y, cv=kf, method="predict_proba")
    y_pred_A = np.argmax(y_pred_proba_A, axis=1)

    resultsA = {
        "Accuracy": accuracy_score(y, y_pred_A),
        "Log Loss": log_loss(y, y_pred_proba_A),
        "Confusion Matrix": confusion_matrix(y, y_pred_A),
        "Classification Report": classification_report(y, y_pred_A),
        "ROC AUC": roc_auc_score(y, y_pred_proba_A[:, 1])
    }

    # --------------------------
    # MODEL B — LEAVE-ONE-OUT CV
    # --------------------------
    modelB = LogisticRegression(max_iter=1000, solver="liblinear")
    loo = LeaveOneOut()

    y_pred_proba_B = cross_val_predict(modelB, X_scaled, y, cv=loo, method="predict_proba")
    y_pred_B = np.argmax(y_pred_proba_B, axis=1)

    resultsB = {
        "Accuracy": accuracy_score(y, y_pred_B),
        "Log Loss": log_loss(y, y_pred_proba_B),
        "Confusion Matrix": confusion_matrix(y, y_pred_B),
        "Classification Report": classification_report(y, y_pred_B),
        "ROC AUC": roc_auc_score(y, y_pred_proba_B[:, 1])
    }

    # --------------------------
    # MODEL SELECTION
    # --------------------------
    selected_model = "B" if resultsB["Accuracy"] > resultsA["Accuracy"] else "A"

    return resultsA, resultsB, selected_model


if __name__ == '__main__':
    ra, rb, sel = compute_metrics()
    print("\nMODEL A RESULTS (K-FOLD):\n", ra)
    print("\nMODEL B RESULTS (LOOCV):\n", rb)
    print("\nSELECTED MODEL:", sel)
