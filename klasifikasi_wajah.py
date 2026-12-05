# Dipakai oleh aplikasi: muat model dan prediksi bentuk wajah dari fitur Tahap 2.
import joblib
import numpy as np
import pandas as pd

def load_model(path='model_bentuk_wajah.joblib'):
    return joblib.load(path)

def predict_shape(bundle, features):
    # features: dict hasil extract_features() dari fitur_wajah.py
    X = pd.DataFrame([features])[bundle['feature_cols']]
    proba = bundle['pipeline'].predict_proba(X)[0]
    order = np.argsort(proba)[::-1]
    classes = bundle['classes']
    return {
        'label': classes[order[0]],
        'confidence': float(proba[order[0]]),
        'top2': [classes[i] for i in order[:2]],
        'proba': {classes[i]: float(proba[i]) for i in range(len(classes))},
    }
