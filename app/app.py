import os
import joblib
import pandas as pd
import streamlit as st
import json

MODEL_PATH = os.path.join("artifacts", "model.joblib")

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error("Model not found. Train the model first.")
        st.stop()
    return joblib.load(MODEL_PATH)


def infer(model, df: pd.DataFrame) -> pd.DataFrame:
    # Align columns using saved feature names if available
    feature_json = os.path.join("artifacts", "feature_names.json")
    if os.path.exists(feature_json):
        with open(feature_json, "r") as f:
            features = json.load(f).get("feature_names", [])
        missing = [c for c in features if c not in df.columns]
        for c in missing:
            df[c] = 0
        df = df[features]
    proba = model.predict_proba(df)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return pd.DataFrame({"fraud_probability": proba, "prediction": pred})


st.set_page_config(page_title="Bank Fraud Detection", page_icon="💳", layout="wide")
st.title("💳 Bank Transaction Fraud Detection")

st.markdown("Upload a CSV with the same columns used for training, excluding the target column.")

uploaded = st.file_uploader("Upload CSV", type=["csv"]) 

model = None
if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.write("Preview:", df.head())
    model = load_model()
    results = infer(model, df)
    st.write("Predictions:")
    st.dataframe(results.head(100))

    download_df = pd.concat([df.reset_index(drop=True), results], axis=1)
    csv = download_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download predictions CSV", csv, "predictions.csv", "text/csv")
else:
    st.info("Please upload a CSV file to score.")
