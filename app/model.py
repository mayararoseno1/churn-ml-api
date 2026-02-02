import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

model = joblib.load(BASE_DIR / "models" / "churn_model.pkl")
features = joblib.load(BASE_DIR / "models" / "features.pkl")

def predict_proba(input_dict):
    df = pd.DataFrame([input_dict])
    df = df.reindex(columns=features, fill_value=0)
    probability = model.predict_proba(df)[0][1]
    return probability
