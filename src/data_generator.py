"""Create synthetic patient records."""
import numpy as np
import pandas as pd

def generate(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(18, 90, n),
        "bmi": rng.normal(27, 5, n).round(1),
        "glucose": rng.normal(110, 30, n).round(0),
        "blood_pressure": rng.normal(125, 18, n).round(0),
        "cholesterol": rng.normal(200, 40, n).round(0),
        "smoker": rng.integers(0, 2, n),
        "prior_admissions": rng.poisson(1, n),
    })
    z = 0.03 * df.age + 0.05 * df.bmi + 0.02 * df.glucose - 7
    df["diabetes"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    z = 0.04 * df.age + 0.01 * df.cholesterol + 0.8 * df.smoker + 0.02 * df.blood_pressure - 9
    df["heart_disease"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    z = 0.6 * df.prior_admissions + 0.02 * df.age - 3
    df["readmitted_30d"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return df

if __name__ == "__main__":
    generate().to_csv("data/patients.csv", index=False)
    print("Saved data/patients.csv")
