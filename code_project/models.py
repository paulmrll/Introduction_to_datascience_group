"""Builds and fits classification models for icing-risk prediction."""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.utils.class_weight import compute_sample_weight
from config import RANDOM_STATE


def build_model(model_name):
    """Create an untrained classifier pipeline or estimator by name."""
    if model_name == "Logistic regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000),
        )
    if model_name == "Gradient boosting":
        return HistGradientBoostingClassifier(
            max_depth=6,
            learning_rate=0.08,
            max_iter=250,
            random_state=RANDOM_STATE,
        )
    if model_name == "Random forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    raise ValueError(f"Unknown model: {model_name}")


def fit_model(model_name, X_features, y_target):
    """Build and train the selected model with class balancing."""
    estimator = build_model(model_name)
    if model_name == "Gradient boosting":
        sample_weights = compute_sample_weight("balanced", y_target)
        estimator.fit(X_features, y_target, sample_weight=sample_weights)
    else:
        estimator.fit(X_features, y_target)
    return estimator