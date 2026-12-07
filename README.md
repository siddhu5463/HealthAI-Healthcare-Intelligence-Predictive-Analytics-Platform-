# HealthAI – Healthcare Intelligence & Predictive Analytics Platform

A demo platform that predicts patient health risks with machine learning and shows the results on an interactive dashboard.

## Features
- **Disease risk prediction**: Random Forest model scores diabetes and heart-disease risk from patient vitals.
- **Hospital readmission prediction**: flags patients likely to return within 30 days.
- **Analytics dashboard**: Streamlit app with patient trends, risk breakdowns, and model metrics.
- **Synthetic data generator**: creates realistic, privacy-safe patient records.

## Tech stack
Python · Pandas · NumPy · scikit-learn · Streamlit · Plotly

## Project structure
```
src/data_generator.py   # creates synthetic patient data
src/train.py            # trains and saves the models
src/predict.py          # loads models and scores a patient
app.py                  # Streamlit dashboard
```

## Quick start
```bash
pip install -r requirements.txt
python src/data_generator.py
python src/train.py
streamlit run app.py
```

## Future work
- FHIR / EHR integration
- Explainable AI with SHAP
- REST API with FastAPI and Docker deployment

> Uses synthetic data only. Not for clinical use.
