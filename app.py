import sys
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append("src")
from predict import predict

st.set_page_config(page_title="HealthAI", layout="wide")
st.title("🩺 HealthAI – Predictive Analytics Dashboard")

df = pd.read_csv("data/patients.csv")
tab1, tab2 = st.tabs(["Analytics", "Risk Prediction"])

with tab1:
    c = st.columns(4)
    c[0].metric("Patients", len(df))
    c[1].metric("Diabetes rate", f"{df.diabetes.mean():.1%}")
    c[2].metric("Heart disease rate", f"{df.heart_disease.mean():.1%}")
    c[3].metric("30-day readmission", f"{df.readmitted_30d.mean():.1%}")
    st.plotly_chart(px.histogram(df, x="age", color="heart_disease", title="Age vs heart disease"), use_container_width=True)
    st.plotly_chart(px.scatter(df.sample(1000), x="bmi", y="glucose", color="diabetes", title="BMI vs glucose"), use_container_width=True)

with tab2:
    p = {
        "age": st.slider("Age", 18, 90, 50),
        "bmi": st.number_input("BMI", 10.0, 60.0, 27.0),
        "glucose": st.number_input("Glucose", 50, 300, 110),
        "blood_pressure": st.number_input("Blood pressure", 80, 200, 125),
        "cholesterol": st.number_input("Cholesterol", 100, 400, 200),
        "smoker": int(st.checkbox("Smoker")),
        "prior_admissions": st.number_input("Prior admissions", 0, 20, 0),
    }
    if st.button("Predict risk"):
        for k, v in predict(p).items():
            st.progress(v, text=f"{k.replace('_', ' ').title()}: {v:.0%}")
