# CKD Predictor Web App

Interactive Streamlit app to estimate risk of Chronic Kidney Disease (CKD) from clinical inputs. The app trains and saves a model automatically on first run (if no saved model exists).

## Features
- Numeric and categorical inputs with helpful ranges
- Clean 3-column layout, no radio buttons
- Kidney health educational section
- Automatic model training/saving, fast inference

## Quickstart

1. Create/activate a Python 3.9+ environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run app.py
```

The first run will train a RandomForest on `ckdData.csv`, save artifacts (`ckd_model.joblib`, `feature_names.json`), and then serve the UI.

## File Overview
- `app.py`: Streamlit UI
- `ckd_pipeline.py`: Data prep, training, loading, and user-input encoding
- `ckdData.csv`: Dataset used for training

## Notes
- This tool is for educational purposes and not medical advice.
- Ensure `ckdData.csv` remains in the same folder when running the app.

"# PCS25-008" 
