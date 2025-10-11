import os
import sys
import argparse
import joblib
import pandas as pd
import json


def main():
    parser = argparse.ArgumentParser(description="Batch predict fraud probabilities")
    parser.add_argument("--model", default=os.path.join("artifacts", "model.joblib"))
    parser.add_argument("--input", required=True, help="CSV file with features")
    parser.add_argument("--output", default="predictions.csv")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Model not found at {args.model}")
        sys.exit(1)

    df = pd.read_csv(args.input)
    # Align columns using saved feature names if available
    feature_json = os.path.join(os.path.dirname(args.model), "feature_names.json")
    if os.path.exists(feature_json):
        with open(feature_json, "r") as f:
            features = json.load(f).get("feature_names", [])
        missing = [c for c in features if c not in df.columns]
        for c in missing:
            df[c] = 0
        df = df[features]
    model = joblib.load(args.model)
    proba = model.predict_proba(df)[:, 1]
    pred = (proba >= 0.5).astype(int)
    out = df.copy()
    out["fraud_probability"] = proba
    out["prediction"] = pred
    out.to_csv(args.output, index=False)
    print(f"Saved predictions to {args.output}")


if __name__ == "__main__":
    main()
