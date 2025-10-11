from __future__ import annotations

import io
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from fraud.data import TARGET_COLUMN, FeatureSpec, generate_synthetic_data, get_default_feature_spec, infer_feature_spec
from fraud.model import TrainConfig, load_pipeline, save_pipeline, train_pipeline

MODEL_PATH_DEFAULT = Path("models/fraud_pipeline.joblib")


def safe_load_pipeline(model_path: Path) -> Optional[object]:
    if model_path.exists():
        try:
            return joblib.load(model_path)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Failed to load existing model: {exc}")
            return None
    return None


st.set_page_config(page_title="Banking Fraud Detection", layout="wide")

st.title("Banking Fraud Detection - AI/ML")

with st.sidebar:
    st.header("Model Management")
    model_path_str = st.text_input("Model path", value=str(MODEL_PATH_DEFAULT))
    model_path = Path(model_path_str)
    model = safe_load_pipeline(model_path)

    if st.button("Generate Synthetic Data and Train"):
        with st.spinner("Generating data and training model..."):
            df = generate_synthetic_data(num_rows=30000, fraud_rate=0.02, random_seed=42)
            result = train_pipeline(df)
            save_pipeline(result.pipeline, model_path)
            st.success(f"Trained. ROC-AUC: {result.metrics['roc_auc']:.3f}, AP: {result.metrics['avg_precision']:.3f}")
            model = result.pipeline

    uploaded = st.file_uploader("Upload CSV for training", type=["csv"], accept_multiple_files=False)
    if uploaded is not None:
        try:
            df_up = pd.read_csv(uploaded)
            if TARGET_COLUMN not in df_up.columns:
                st.error(f"Uploaded CSV must contain target column '{TARGET_COLUMN}' for training.")
            else:
                if st.button("Train on Uploaded CSV"):
                    with st.spinner("Training on uploaded data..."):
                        result = train_pipeline(df_up)
                        save_pipeline(result.pipeline, model_path)
                        st.success(
                            f"Trained. ROC-AUC: {result.metrics['roc_auc']:.3f}, AP: {result.metrics['avg_precision']:.3f}"
                        )
                        model = result.pipeline
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to read uploaded CSV: {exc}")

st.markdown("---")

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Single Prediction")

    with st.expander("Input Features", expanded=True):
        # Default spec based on synthetic generator
        spec = get_default_feature_spec()

        transaction_amount = st.number_input("Transaction amount", min_value=0.0, value=120.0, step=1.0)
        account_age_days = st.number_input("Account age (days)", min_value=0.0, value=200.0, step=1.0)
        tx_count_24h = st.number_input("Transactions in last 24h", min_value=0, value=1, step=1)
        avg_amount_24h = st.number_input("Avg amount last 24h", min_value=0.0, value=50.0, step=1.0)
        num_chargedback_90d = st.number_input("Chargebacks last 90d", min_value=0, value=0, step=1)
        merchant_risk_score = st.slider("Merchant risk score", 0.0, 1.0, 0.2, 0.01)
        hour_of_day = st.slider("Hour of day", 0, 23, 12, 1)
        distance_km = st.number_input("Distance (km)", min_value=0.0, value=5.0, step=0.5)

        card_present = st.selectbox("Card present", options=["yes", "no"], index=0)
        channel = st.selectbox("Channel", options=["in_person", "web", "mobile"], index=1)
        device_type = st.selectbox("Device type", options=["android", "ios", "web"], index=0)
        country = st.selectbox(
            "Country",
            options=["US", "UK", "FR", "DE", "IN", "CA", "AU", "BR", "MX", "SG"],
            index=0,
        )
        merchant_category = st.selectbox(
            "Merchant category",
            options=["grocery", "electronics", "travel", "clothing", "gas", "digital", "restaurants"],
            index=0,
        )

    input_row = {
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
    }

    if st.button("Predict Fraud Probability"):
        if model is None:
            st.warning("No model loaded. Train a model from the sidebar first.")
        else:
            df_input = pd.DataFrame([input_row])
            proba = float(model.predict_proba(df_input)[0, 1])
            st.metric("Fraud probability", f"{proba:.3f}")
            st.progress(min(1.0, max(0.0, proba)))

with col_right:
    st.subheader("Batch Scoring")
    st.write("Upload a CSV without the target column to score fraud probability for each row.")

    uploaded_score = st.file_uploader("Upload CSV for scoring", type=["csv"], accept_multiple_files=False, key="score")
    if uploaded_score is not None:
        try:
            df_score = pd.read_csv(uploaded_score)
            if model is None:
                st.warning("No model loaded. Train a model from the sidebar first.")
            else:
                with st.spinner("Scoring..."):
                    probs = model.predict_proba(df_score)[:, 1]
                    df_out = df_score.copy()
                    df_out["fraud_probability"] = probs
                st.success("Completed scoring.")
                st.dataframe(df_out.head(50))

                csv_buf = io.StringIO()
                df_out.to_csv(csv_buf, index=False)
                st.download_button("Download scored CSV", csv_buf.getvalue(), file_name="scored.csv", mime="text/csv")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to score: {exc}")

st.markdown("---")

st.caption(
    "This demo uses synthetic data and a scikit-learn pipeline (preprocessing + classifier)."
)
