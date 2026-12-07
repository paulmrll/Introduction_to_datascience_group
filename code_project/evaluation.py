"""Computes classification metrics and selects probability thresholds for target recall."""


import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)
from config import TARGET_RECALL


def compute_classification_metrics(y_true, positive_proba, decision_threshold=0.5):
    """Compute binary classification metrics and threshold-free ranking scores."""
    predicted_labels = positive_proba >= decision_threshold
    return {
        "Accuracy": accuracy_score(y_true, predicted_labels),
        "Recall": recall_score(y_true, predicted_labels),
        "Precision": precision_score(y_true, predicted_labels, zero_division=0),
        "F1": f1_score(y_true, predicted_labels, zero_division=0),
        "ROC AUC": roc_auc_score(y_true, positive_proba),
        "Avg precision": average_precision_score(y_true, positive_proba),
    }


def select_threshold_for_recall(y_true, positive_proba, target_recall=TARGET_RECALL):
    """Select the highest probability threshold that achieves at least `target_recall`."""
    _, recalls, thresholds = precision_recall_curve(y_true, positive_proba)
    valid_thresholds = []
    for (rec, tresh) in zip(recalls, thresholds):
        if (rec >= target_recall):
            valid_thresholds.append(tresh)
    if (valid_thresholds):
        return max(valid_thresholds)
    else :
        return 0.5