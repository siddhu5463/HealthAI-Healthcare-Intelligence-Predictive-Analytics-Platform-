"""Train one risk model per target and save it."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

FEATURES = ["age", "bmi", "glucose", "blood_pressure", "cholesterol", "smoker", "prior_admissions"]
TARGETS = ["diabetes", "heart_disease", "readmitted_30d"]

def main():
    df = pd.read_csv("data/patients.csv")
    models = {}
    for t in TARGETS:
        X_tr, X_te, y_tr, y_te = train_test_split(df[FEATURES], df[t], test_size=0.2, random_state=0)
        m = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=0).fit(X_tr, y_tr)
        print(f"{t}: ROC-AUC = {roc_auc_score(y_te, m.predict_proba(X_te)[:, 1]):.3f}")
        models[t] = m
    joblib.dump(models, "models.pkl")

if __name__ == "__main__":
    main()
