from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import RandomOverSampler

# Optional XGBoost import with graceful fallback
try:
    from xgboost import XGBClassifier  # type: ignore
    _XGB_AVAILABLE = True
except Exception:  # pragma: no cover
    XGBClassifier = None  # type: ignore
    _XGB_AVAILABLE = False
from sklearn.ensemble import HistGradientBoostingClassifier


@dataclass
class TrainConfig:
    random_state: int
    test_size: float
    sampling_strategy: Optional[float]
    model_params: dict


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.columns.tolist()
    numeric_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
        ],
        remainder="drop",
        n_jobs=None,
    )


def make_model(model_params: dict):
    if _XGB_AVAILABLE:
        params = {
            "n_estimators": 300,
            "max_depth": 5,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "reg_alpha": 0.0,
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "n_jobs": -1,
            "random_state": model_params.get("random_state", 42),
        }
        params.update(model_params)
        return XGBClassifier(**params)  # type: ignore
    # Fallback to HistGradientBoosting when XGBoost is unavailable
    hgb_params = {
        "learning_rate": model_params.get("learning_rate", 0.1),
        "max_depth": model_params.get("max_depth", None),
        "max_iter": model_params.get("n_estimators", 300),
        "l2_regularization": model_params.get("reg_lambda", 0.0),
        "random_state": model_params.get("random_state", 42),
    }
    return HistGradientBoostingClassifier(**hgb_params)


def build_pipeline(preprocessor: ColumnTransformer, model) -> Pipeline:
    return Pipeline([
        ("preprocess", preprocessor),
        ("model", model),
    ])


def fit_with_resampling(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, sampling_strategy: Optional[float], random_state: int) -> Pipeline:
    if sampling_strategy and sampling_strategy > 0:
        ros = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=random_state)
        X_res, y_res = ros.fit_resample(X, y)
        return pipeline.fit(X_res, y_res)
    return pipeline.fit(X, y)


def evaluate(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Tuple[str, float]:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, y_pred, digits=4)
    auc = roc_auc_score(y_test, y_proba)
    return report, auc
