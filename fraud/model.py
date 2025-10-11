from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from .data import TARGET_COLUMN, FeatureSpec, get_default_feature_spec, infer_feature_spec
from .features import build_preprocessor


@dataclass
class TrainConfig:
    model_type: str = "rf"  # "rf" or "logreg"
    test_size: float = 0.2
    random_state: int = 42
    n_splits_cv: int = 5
    rf_n_estimators: int = 300
    rf_max_depth: Optional[int] = None
    rf_min_samples_leaf: int = 1


@dataclass
class TrainResult:
    pipeline: Pipeline
    metrics: Dict[str, float]


def build_model(model_type: str, random_state: int) -> object:
    if model_type == "rf":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=1,
            n_jobs=-1,
            random_state=random_state,
            class_weight="balanced_subsample",
        )
    elif model_type == "logreg":
        return LogisticRegression(
            solver="lbfgs", max_iter=200, n_jobs=-1, class_weight="balanced"
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")


def train_pipeline(
    dataframe: pd.DataFrame,
    feature_spec: Optional[FeatureSpec] = None,
    config: Optional[TrainConfig] = None,
) -> TrainResult:
    if config is None:
        config = TrainConfig()

    if feature_spec is None:
        feature_spec = infer_feature_spec(dataframe, target_col=TARGET_COLUMN)

    X = dataframe[feature_spec.numeric_features + feature_spec.categorical_features]
    y = dataframe[TARGET_COLUMN].astype(int)

    preprocessor = build_preprocessor(
        numeric_features=feature_spec.numeric_features,
        categorical_features=feature_spec.categorical_features,
    )

    estimator = build_model(model_type=config.model_type, random_state=config.random_state)

    pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state, stratify=y
    )

    pipeline.fit(X_train, y_train)

    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "avg_precision": float(average_precision_score(y_test, y_proba)),
        # Accuracy can be misleading for imbalanced data; include but interpret carefully
        "accuracy": float((y_pred == y_test).mean()),
    }

    return TrainResult(pipeline=pipeline, metrics=metrics)


def save_pipeline(pipeline: Pipeline, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)


def load_pipeline(path: str | Path) -> Pipeline:
    return joblib.load(path)
