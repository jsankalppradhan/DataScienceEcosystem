from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


TARGET_COLUMN = "is_fraud"


@dataclass(frozen=True)
class FeatureSpec:
    numeric_features: List[str]
    categorical_features: List[str]


def get_default_feature_spec() -> FeatureSpec:
    numeric_features = [
        "transaction_amount",
        "account_age_days",
        "tx_count_24h",
        "avg_amount_24h",
        "num_chargedback_90d",
        "merchant_risk_score",
        "hour_of_day",
        "distance_km",
    ]
    categorical_features = [
        "card_present",
        "channel",
        "device_type",
        "country",
        "merchant_category",
    ]
    return FeatureSpec(numeric_features=numeric_features, categorical_features=categorical_features)


def infer_feature_spec(dataframe: pd.DataFrame, target_col: str = TARGET_COLUMN) -> FeatureSpec:
    feature_columns = [col for col in dataframe.columns if col != target_col]
    numeric_features: List[str] = []
    categorical_features: List[str] = []
    for column_name in feature_columns:
        if pd.api.types.is_numeric_dtype(dataframe[column_name]):
            numeric_features.append(column_name)
        else:
            categorical_features.append(column_name)
    return FeatureSpec(numeric_features=numeric_features, categorical_features=categorical_features)


def load_dataset(file_path: str) -> pd.DataFrame:
    dataframe = pd.read_csv(file_path)
    return dataframe


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_data(
    num_rows: int = 10000,
    fraud_rate: float = 0.02,
    random_seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)

    countries = np.array(["US", "UK", "FR", "DE", "IN", "CA", "AU", "BR", "MX", "SG"])
    country_probabilities = np.array([0.35, 0.08, 0.07, 0.07, 0.16, 0.07, 0.05, 0.06, 0.05, 0.04])

    channels = np.array(["in_person", "web", "mobile"])
    channel_probabilities = np.array([0.55, 0.30, 0.15])

    device_types = np.array(["android", "ios", "web"])
    device_probabilities = np.array([0.4, 0.35, 0.25])

    merchant_categories = np.array(["grocery", "electronics", "travel", "clothing", "gas", "digital", "restaurants"])
    merchant_category_probabilities = np.array([0.22, 0.14, 0.10, 0.18, 0.10, 0.14, 0.12])

    transaction_amount = rng.lognormal(mean=3.0, sigma=0.9, size=num_rows)  # median ~20, heavy tail
    account_age_days = rng.gamma(shape=5.0, scale=40.0, size=num_rows)  # mean ~200 days
    tx_count_24h = rng.poisson(lam=2.5, size=num_rows)
    avg_amount_24h = rng.lognormal(mean=2.7, sigma=0.7, size=num_rows)
    num_chargedback_90d = rng.poisson(lam=0.05, size=num_rows)
    merchant_risk_score = rng.uniform(0.0, 1.0, size=num_rows)
    hour_of_day = rng.integers(low=0, high=24, size=num_rows)
    distance_km = rng.exponential(scale=10.0, size=num_rows)

    card_present = rng.choice(["yes", "no"], size=num_rows, p=[0.62, 0.38])
    channel = rng.choice(channels, size=num_rows, p=channel_probabilities)
    device_type = rng.choice(device_types, size=num_rows, p=device_probabilities)
    country = rng.choice(countries, size=num_rows, p=country_probabilities)
    merchant_category = rng.choice(merchant_categories, size=num_rows, p=merchant_category_probabilities)

    # Risk model for synthetic labels
    log_odds_base = np.log(fraud_rate / (1.0 - fraud_rate))

    high_amount = (transaction_amount > 200.0).astype(float)
    very_high_amount = (transaction_amount > 1000.0).astype(float)
    is_card_not_present = (card_present == "no").astype(float)
    is_online = (channel != "in_person").astype(float)
    is_night = ((hour_of_day < 6) | (hour_of_day > 22)).astype(float)
    risky_merchant = np.isin(merchant_category, ["electronics", "digital", "travel"]).astype(float)
    risky_country = np.isin(country, ["BR", "MX", "IN"]).astype(float)

    contribution = (
        0.0
        + 1.8 * is_card_not_present
        + 1.1 * is_online
        + 0.6 * is_night
        + 1.2 * risky_merchant
        + 0.7 * risky_country
        + 1.0 * high_amount
        + 0.8 * very_high_amount
        + 0.9 * (merchant_risk_score > 0.7)
        + 0.6 * (distance_km > 50.0)
        + 0.7 * (num_chargedback_90d > 0)
        + 0.4 * (account_age_days < 30.0)
        + 0.5 * (tx_count_24h > 10)
        + 0.4 * (avg_amount_24h > 150.0)
    ).astype(float)

    noise = rng.normal(loc=0.0, scale=0.8, size=num_rows)
    log_odds = log_odds_base + contribution + noise
    fraud_probability = _sigmoid(log_odds)

    is_fraud = (rng.random(size=num_rows) < fraud_probability).astype(int)

    dataframe = pd.DataFrame(
        {
            "transaction_amount": transaction_amount,
            "account_age_days": account_age_days,
            "tx_count_24h": tx_count_24h,
            "avg_amount_24h": avg_amount_24h,
            "num_chargedback_90d": num_chargedback_90d,
            "merchant_risk_score": merchant_risk_score,
            "hour_of_day": hour_of_day,
            "distance_km": distance_km,
            "card_present": card_present,
            "channel": channel,
            "device_type": device_type,
            "country": country,
            "merchant_category": merchant_category,
            TARGET_COLUMN: is_fraud,
        }
    )

    return dataframe
