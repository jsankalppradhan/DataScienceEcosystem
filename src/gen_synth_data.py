import os
import argparse
import csv
import random
from typing import List


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic credit card fraud-like dataset (no external deps)")
    parser.add_argument("--output", default=os.path.join("data", "creditcard.csv"))
    parser.add_argument("--n_samples", type=int, default=5000)
    parser.add_argument("--n_features", type=int, default=30)
    parser.add_argument("--fraud_ratio", type=float, default=0.005)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.random_state)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    feature_cols: List[str] = [f"V{i+1}" for i in range(args.n_features)]
    headers = feature_cols + ["Amount", "Class"]

    num_frauds = max(1, int(args.n_samples * args.fraud_ratio))
    num_legit = args.n_samples - num_frauds

    def gen_row(is_fraud: bool) -> List[float]:
        # Legit transactions centered near 0, fraud with shifted means and higher variance
        base_mu = 0.0 if not is_fraud else 0.7
        base_sigma = 1.0 if not is_fraud else 1.8
        features = [random.gauss(base_mu, base_sigma) for _ in feature_cols]
        # Amount: log-normal-ish using exp of normal
        amount_mu = 3.0 if not is_fraud else 4.0
        amount_sigma = 1.0 if not is_fraud else 1.2
        amount = max(0.0, (2.71828 ** random.gauss(amount_mu, amount_sigma)))
        klass = 1 if is_fraud else 0
        return features + [amount, klass]

    rows: List[List[float]] = []
    for _ in range(num_legit):
        rows.append(gen_row(False))
    for _ in range(num_frauds):
        rows.append(gen_row(True))
    random.shuffle(rows)

    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"Wrote synthetic dataset to {args.output} with {len(rows)} rows and {len(headers)} columns")


if __name__ == "__main__":
    main()
