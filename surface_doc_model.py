"""Predict surface DOC with the fitted surface random-forest artifact."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "RF_DOC_model_compressed.joblib"


def load_surface_model(model_path=DEFAULT_MODEL_PATH):
    """Return the fitted model and its saved, ordered feature names."""
    artifact = joblib.load(model_path)
    return artifact["model"], list(artifact["feature_cols"])


def predict_surface_doc(data: pd.DataFrame, model_path=DEFAULT_MODEL_PATH) -> np.ndarray:
    """Predict surface DOC in µmol/L for each row of a feature table."""
    model, feature_names = load_surface_model(model_path)
    missing = [name for name in feature_names if name not in data.columns]
    if missing:
        raise ValueError(f"Missing surface-model features: {missing}")
    features = data.loc[:, feature_names].apply(pd.to_numeric, errors="coerce")
    features = features.replace(-999, np.nan)
    # Forests trained on arrays expect columns in the stored order without names.
    inputs = features if hasattr(model, "feature_names_in_") else features.to_numpy()
    return np.asarray(model.predict(inputs), dtype=float)
