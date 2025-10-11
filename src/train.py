import os
import json
import joblib
import yaml
from pathlib import Path
from typing import Any, Dict
import pandas as pd

from .data_utils import load_dataset, train_test_split_stratified
from .modeling import TrainConfig, build_preprocessor, make_model, build_pipeline, fit_with_resampling, evaluate


def read_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    cfg = read_config("src/config.yaml")
    data_path = cfg["data"]["path"]
    target = cfg["data"]["target"]
    artifacts_dir = Path(cfg["artifacts"]["dir"]).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset(data_path, target)
    X_train, X_test, y_train, y_test = train_test_split_stratified(X, y, cfg["train"]["test_size"], cfg["random_state"]) 

    preprocessor = build_preprocessor(X_train)

    model_params = cfg.get(cfg["model_type"], {})
    model_params = {**model_params, "random_state": cfg["random_state"]}
    model = make_model(model_params)

    pipeline = build_pipeline(preprocessor, model)

    pipeline = fit_with_resampling(pipeline, X_train, y_train, cfg["train"].get("sampling_strategy"), cfg["random_state"]) 

    report, auc = evaluate(pipeline, X_test, y_test)
    metrics = {"roc_auc": auc, "classification_report": report}

    joblib.dump(pipeline, artifacts_dir / cfg["artifacts"]["model"]) 
    # Save feature order used by the preprocessor so inference can align columns
    feature_path = artifacts_dir / "feature_names.json"
    with open(feature_path, "w") as f:
        json.dump({"feature_names": X_train.columns.tolist()}, f)

    with open(artifacts_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Training completed")
    print(json.dumps({"roc_auc": auc}, indent=2))


if __name__ == "__main__":
    main()
