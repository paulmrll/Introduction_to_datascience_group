"""Generates and saves evaluation and exploratory figures for icing-risk models."""

import os
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_recall_curve,
    recall_score,
    precision_score,
    ConfusionMatrixDisplay,
    confusion_matrix,
)


def save_figure(figure_name):
    """Save the current matplotlib figure as a PDF under `figures/`."""
    plt.tight_layout()
    plt.savefig(f"figures/{figure_name}.pdf")
    plt.close()


def plot_seasonality(model_df):
    """Plot monthly percentage of days with icing-favourable conditions."""
    monthly_risk_pct = model_df.groupby("month")["freezing_risk"].mean() * 100
    plt.figure(figsize=(7, 4))
    plt.bar(monthly_risk_pct.index, monthly_risk_pct.values, color="blue")
    plt.xticks(range(1, 13))
    plt.xlabel("Month")
    plt.ylabel("Days with icing-favourable conditions (%)")
    plt.title("Figure 1. Icing risk is concentrated in winter")
    save_figure("fig1_seasonality")


def plot_model_comparison(test_results_df):
    """Plot bar chart comparing Recall, Precision, and F1 across models on test data."""
    comparison_cols = ["Recall", "Precision", "F1"]
    test_results_df.loc[:, comparison_cols].plot(kind="bar", figsize=(8, 4.5))
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Score")
    plt.xlabel("")
    plt.title("Figure 2. Baseline vs models on the test set (2021-2026)")
    plt.ylim(0, 1)
    save_figure("fig2_model_comparison")


def plot_precision_recall(y_test, test_positive_proba, test_predictions, best_model_name, chosen_threshold):
    """Plot the precision-recall curve, chosen operating point, and random baseline."""
    pr_precision, pr_recall, _ = precision_recall_curve(y_test, test_positive_proba)
    plt.figure(figsize=(6, 4.5))
    plt.plot(pr_recall, pr_precision, color="blue", label=best_model_name)
    plt.scatter(
        [recall_score(y_test, test_predictions)],
        [precision_score(y_test, test_predictions)],
        color="red",
        zorder=3,
        label=f"chosen threshold ({chosen_threshold:.2f})",
    )
    plt.axhline(y_test.mean(), color="gray", linestyle="--", label="random guessing")
    plt.xlabel("Recall (share of risk days caught)")
    plt.ylabel("Precision (share of alerts that are correct)")
    plt.title("Figure 3. Precision-recall trade-off (test set)")
    plt.legend()
    save_figure("fig3_precision_recall")


def plot_yearly_risk(model_df):
    """Plot yearly share of risk days and mark the start of the test period."""
    yearly_risk_pct = model_df.groupby("year")["freezing_risk"].mean() * 100
    plt.figure(figsize=(7.5, 4))
    plt.plot(yearly_risk_pct.index, yearly_risk_pct.values, marker="o", color="blue")
    plt.axvline(2020.5, linestyle="--", color="gray")
    plt.text(2020.7, yearly_risk_pct.max(), "test period", va="top")
    plt.xlabel("Year")
    plt.ylabel("Days with icing-favourable conditions (%)")
    plt.title("Figure 4. Yearly share of risk days")
    save_figure("fig4_yearly")


def plot_errors_by_month(errors_by_month_df):
    """Plot monthly counts of false positives and false negatives on the test set."""
    errors_by_month_df[["FP", "FN"]].rename(
        columns={"FP": "False alarms", "FN": "Missed risk days"}
    ).plot(
        kind="bar", figsize=(7.5, 4), color=["orange", "red"]
    )
    plt.xlabel("Month")
    plt.ylabel("Number of days (test set)")
    plt.title("Figure 5. When does the model make mistakes?")
    plt.xticks(rotation=0)
    save_figure("fig5_errors_by_month")


def plot_feature_importance(feature_importance_series):
    """Plot the top 10 features ranked by drop in average precision."""
    feature_importance_series.head(10)[::-1].plot(kind="barh", figsize=(7, 4.5), color="blue")
    plt.xlabel("Drop in average precision when the feature is shuffled")
    plt.title("Figure 6. Most useful inputs")
    save_figure("fig6_importance")


def plot_confusion_matrix(y_true, y_pred):
    """Plot and save the test-set confusion matrix for binary risk predictions."""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No risk", "Freezing risk"]
    )
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)

    ax.set_title("Figure 7. Confusion Matrix (Test set)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig("figures/fig7_confusion_matrix.pdf")
    plt.close()