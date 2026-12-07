"""Runs the end-to-end icing-risk pipeline: data prep, training, evaluation, plots, and inference."""


import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)
from sklearn.inspection import permutation_importance

from config import RANDOM_STATE, TARGET_RECALL
from data import load_and_clean_data, create_features, get_feature_columns
from models import fit_model
from evaluation import compute_classification_metrics, select_threshold_for_recall
from plotting import (
    plot_seasonality,
    plot_model_comparison,
    plot_precision_recall,
    plot_yearly_risk,
    plot_errors_by_month,
    plot_feature_importance,
    plot_confusion_matrix
)
from predict import(
    predict_next_day
)



def main():
    clean_weather_df = load_and_clean_data()
    featured_weather_df = create_features(clean_weather_df)
    feature_cols, station_dummy_cols = get_feature_columns(featured_weather_df)

    model_df = (
        featured_weather_df.dropna(subset=feature_cols + ["freezing_risk"])
        .assign(freezing_risk=lambda frame: frame["freezing_risk"].astype(int))
        .reset_index(drop=True)
    )

    train_df = model_df[model_df["year"] <= 2015]
    validation_df = model_df[(model_df["year"] >= 2016) & (model_df["year"] <= 2020)]
    train_val_df = model_df[model_df["year"] <= 2020]
    test_df = model_df[model_df["year"] >= 2021]

    X_train, y_train = train_df[feature_cols], train_df["freezing_risk"]
    X_val, y_val = validation_df[feature_cols], validation_df["freezing_risk"]
    X_train_val, y_train_val = train_val_df[feature_cols], train_val_df["freezing_risk"]
    X_test, y_test = test_df[feature_cols], test_df["freezing_risk"]

    print(f"Split sizes -> train: {len(train_df)} | validation: {len(validation_df)} | test: {len(test_df)}")
    print(f"Risk share  -> train: {y_train.mean():.4f} | val: {y_val.mean():.4f} | test: {y_test.mean():.4f}")

    candidate_models = ["Logistic regression", "Gradient boosting", "Random forest"]

    majority_class = int(y_train.mode()[0])
    val_baseline_preds = np.full(len(y_val), majority_class)
    print("\nBaseline (always predict the majority class) on validation:")
    print(
        f"  accuracy {accuracy_score(y_val, val_baseline_preds):.4f} | "
        f"recall {recall_score(y_val, val_baseline_preds, zero_division=0):.4f}"
    )

    validation_scores = {}
    for model_name in candidate_models:
        fitted_val_model = fit_model(model_name, X_train, y_train)
        val_positive_proba = fitted_val_model.predict_proba(X_val)[:, 1]
        validation_scores[model_name] = compute_classification_metrics(y_val, val_positive_proba)

    validation_results_df = pd.DataFrame(validation_scores).T
    print("\nValidation results (default threshold 0.5):")
    print(validation_results_df.round(4))

    best_model_name = validation_results_df["Avg precision"].idxmax()
    print(f"\nPicked model (highest average precision on validation): {best_model_name}")

    selected_val_model = fit_model(best_model_name, X_train, y_train)
    val_prediction_proba = selected_val_model.predict_proba(X_val)[:, 1]
    chosen_threshold = select_threshold_for_recall(y_val, val_prediction_proba)
    print(f"Chosen threshold: {chosen_threshold:.4f} (aiming for {TARGET_RECALL} recall on validation)")

    final_model = fit_model(best_model_name, X_train_val, y_train_val)
    test_positive_proba = final_model.predict_proba(X_test)[:, 1]
    test_predictions = test_positive_proba >= chosen_threshold

    test_result_rows = {}
    test_baseline_preds = np.full(len(y_test), majority_class)
    test_result_rows["Baseline (majority)"] = {
        "Accuracy": accuracy_score(y_test, test_baseline_preds),
        "Recall": 0.0,
        "Precision": 0.0,
        "F1": 0.0,
        "ROC AUC": 0.5,
        "Avg precision": y_test.mean(),
    }
    for model_name in candidate_models:
        tv_model = fit_model(model_name, X_train_val, y_train_val)
        tv_test_proba = tv_model.predict_proba(X_test)[:, 1]
        test_result_rows[f"{model_name} (thr 0.5)"] = compute_classification_metrics(
            y_test, tv_test_proba, decision_threshold=0.5
        )
    test_result_rows[f"{best_model_name} (tuned thr {chosen_threshold:.2f})"] = compute_classification_metrics(
        y_test, test_positive_proba, decision_threshold=chosen_threshold
    )

    test_results_df = pd.DataFrame(test_result_rows).T.round(4)
    print("\nTEST results (2021-2026):")
    print(test_results_df)

    os.makedirs("results", exist_ok=True)
    test_results_df.to_csv("results/test_metrics.csv")

    print("\nConfusion matrix (rows = actual 0/1, columns = predicted 0/1):")
    print(confusion_matrix(y_test, test_predictions))

    expanding_window_rows = []
    for window_start in (2006, 2011, 2016, 2021):
        window_train_df = model_df[model_df["year"] < window_start]
        window_eval_df = model_df[
            (model_df["year"] >= window_start) & (model_df["year"] < window_start + 5)
        ]
        if window_eval_df.empty:
            continue
        for model_name in candidate_models:
            window_model = fit_model(model_name, window_train_df[feature_cols], window_train_df["freezing_risk"])
            window_proba = window_model.predict_proba(window_eval_df[feature_cols])[:, 1]
            expanding_window_rows.append({
                "period": f"{window_start}-{window_start + 4}",
                "model": model_name,
                "ROC AUC": roc_auc_score(window_eval_df["freezing_risk"], window_proba),
                "Avg precision": average_precision_score(window_eval_df["freezing_risk"], window_proba),
            })

    expanding_window_df = pd.DataFrame(expanding_window_rows)
    print("\nExpanding-window average precision:")
    print(expanding_window_df.pivot(index="period", columns="model", values="Avg precision").round(3))
    expanding_window_df.to_csv("results/expanding_window.csv", index=False)

    test_station_series = test_df[station_dummy_cols].idxmax(axis=1).str.removeprefix("st_")

    error_analysis_df = pd.DataFrame({
        "station": test_station_series,
        "month": test_df["month"],
        "year": test_df["year"],
        "y": y_test.values,
        "pred": test_predictions,
    }, index=test_df.index)

    error_analysis_df["FP"] = ((error_analysis_df["pred"] == 1) & (error_analysis_df["y"] == 0)).astype(int)
    error_analysis_df["FN"] = ((error_analysis_df["pred"] == 0) & (error_analysis_df["y"] == 1)).astype(int)
    error_analysis_df["TP"] = ((error_analysis_df["pred"] == 1) & (error_analysis_df["y"] == 1)).astype(int)

    errors_by_month_df = error_analysis_df.groupby("month")[["TP", "FP", "FN"]].sum()
    errors_by_station_df = error_analysis_df.groupby("station")[["TP", "FP", "FN"]].sum()
    errors_by_station_df["Recall"] = (
        errors_by_station_df["TP"] / (errors_by_station_df["TP"] + errors_by_station_df["FN"]).replace(0, np.nan)
    )
    errors_by_station_df["Precision"] = (
        errors_by_station_df["TP"] / (errors_by_station_df["TP"] + errors_by_station_df["FP"]).replace(0, np.nan)
    )

    print("\nLowest-precision stations (at least 30 actual risk days):")
    print(
        errors_by_station_df[(errors_by_station_df["TP"] + errors_by_station_df["FN"]) >= 30]
        .sort_values("Precision")
        .head(5)
        .round(3)
    )

    val_sample_df = validation_df.sample(min(8000, len(validation_df)), random_state=RANDOM_STATE)
    perm_importance = permutation_importance(
        final_model,
        val_sample_df[feature_cols],
        val_sample_df["freezing_risk"],
        scoring="average_precision",
        n_repeats=5,
        random_state=RANDOM_STATE,
    )
    feature_importance_series = pd.Series(
        perm_importance.importances_mean, index=feature_cols
    ).sort_values(ascending=False)
    print("\nTop 10 most influential features:")
    print(feature_importance_series.head(10).round(4))

    os.makedirs("figures", exist_ok=True)

    plot_seasonality(model_df)
    plot_model_comparison(test_results_df)
    plot_precision_recall(y_test, test_positive_proba, test_predictions, best_model_name, chosen_threshold)
    plot_yearly_risk(model_df)
    plot_errors_by_month(errors_by_month_df)
    plot_feature_importance(feature_importance_series)
    plot_confusion_matrix(y_test, test_predictions)

    results = predict_next_day(
    model=final_model,
    latest_data=clean_weather_df,
    feature_cols=feature_cols,
    threshold=chosen_threshold
    )

    print(results)


if __name__ == "__main__":
    main()