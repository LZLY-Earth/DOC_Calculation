"""Predict calibrated profile normDOC and optional profile DOC."""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PACKAGE_ROOT / "models" / "rf_doc_norm_best_model_calibrated_compressed.joblib"

# The saved joblib names this package when deserializing the wrapper class.
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))


def load_profile_model(model_path=DEFAULT_MODEL_PATH):
    """Load the model, including calibration parameters stored in joblib."""
    return joblib.load(model_path)


def predict_profile_normdoc(
    data: pd.DataFrame, surface_doc, model_path=DEFAULT_MODEL_PATH
) -> np.ndarray:
    """Predict calibrated normDOC using the supplied surface DOC for each row."""
    model = load_profile_model(model_path)
    feature_names = list(model.feature_names_in_)
    missing = [name for name in feature_names if name != "DOC_surf" and name not in data.columns]
    if missing:
        raise ValueError(f"Missing profile-model features: {missing}")

    surface = np.asarray(surface_doc, dtype=float)
    if surface.ndim == 0:
        surface = np.full(len(data), surface.item())
    if surface.ndim != 1 or len(surface) != len(data):
        raise ValueError("surface_doc must be a scalar or one value per profile row")
    if not np.isfinite(surface).all() or np.any(surface <= 0):
        raise ValueError("surface_doc values must be finite and positive")

    features = data.reindex(columns=feature_names).apply(pd.to_numeric, errors="coerce")
    features = features.replace(-999, np.nan)
    features.loc[:, "DOC_surf"] = surface
    return np.asarray(model.predict(features), dtype=float)


def predict_profile_doc(
    data: pd.DataFrame, surface_doc, model_path=DEFAULT_MODEL_PATH
) -> np.ndarray:
    """Return profile DOC in µmol/L from calibrated normDOC × surface DOC."""
    normalized = predict_profile_normdoc(data, surface_doc, model_path)
    return normalized * np.asarray(surface_doc, dtype=float)
