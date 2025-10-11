## Bank Fraud Detection (AI/ML) with Streamlit

- Training pipeline in `src/train.py` using XGBoost + scaling + optional RandomOverSampler.
- Config in `src/config.yaml`. Default expects `data/creditcard.csv` with `Class` target.
- Artifacts saved to `artifacts/`.
- Streamlit app in `app/app.py` for batch CSV scoring.

### Quickstart

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place dataset:
   - Put `creditcard.csv` into `data/`.
3. Train model:
   ```bash
   python -m src.train
   ```
4. Run app:
   ```bash
   streamlit run app/app.py
   ```

Notes:
- Adjust `src/config.yaml` for different datasets/columns and parameters.
- The model expects the same features at inference as seen in training.
