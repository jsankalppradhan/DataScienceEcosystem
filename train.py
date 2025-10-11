from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fraud.data import TARGET_COLUMN, get_default_feature_spec, generate_synthetic_data, load_dataset
from fraud.model import TrainConfig, load_pipeline, save_pipeline, train_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train fraud detection model")
    parser.add_argument("--data", type=str, default="data/synthetic.csv", help="Path to CSV with training data")
    parser.add_argument("--model-out", type=str, default="models/fraud_pipeline.joblib", help="Where to save trained pipeline")
    parser.add_argument("--model-type", type=str, default="rf", choices=["rf", "logreg"], help="Model type")
    parser.add_argument("--rows", type=int, default=20000, help="If synthetic, how many rows to generate")
    parser.add_argument("--fraud-rate", type=float, default=0.02, help="Base fraud rate for synthetic data")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_path = Path(args.data)
    if data_path.exists():
        df = load_dataset(str(data_path))
    else:
        df = generate_synthetic_data(num_rows=args.rows, fraud_rate=args.fraud_rate, random_seed=args.seed)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(data_path, index=False)

    config = TrainConfig(model_type=args.model_type, random_state=args.seed)
    result = train_pipeline(df, feature_spec=None, config=config)

    print("Metrics:", result.metrics)

    save_pipeline(result.pipeline, args.model_out)
    print(f"Saved model to {args.model_out}")


if __name__ == "__main__":
    main()
