"""Score one patient with the saved models."""
import joblib
import pandas as pd
from train import FEATURES

def predict(patient: dict, path="models.pkl"):
    models = joblib.load(path)
    X = pd.DataFrame([patient])[FEATURES]
    return {t: float(m.predict_proba(X)[0, 1]) for t, m in models.items()}
