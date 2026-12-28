"""Prediction-only calibration wrapper for the fitted normDOC RF pipeline."""

import numpy as np


class CalibratedNormDOCModel:
    """Apply calibration parameters stored in the fitted joblib object."""

    def __init__(self, base_model, *, factor, exponent):
        self.base_model = base_model
        self.factor = factor
        self.exponent = exponent

    @property
    def feature_names_in_(self):
        return self.base_model.feature_names_in_

    @property
    def n_features_in_(self):
        return self.base_model.n_features_in_

    @property
    def named_steps(self):
        return self.base_model.named_steps

    def predict_raw(self, X, **predict_params):
        """Return the unchanged random-forest normDOC prediction."""
        return self.base_model.predict(X, **predict_params)

    def predict(self, X, **predict_params):
        """Apply the factor and exponent stored in this model object."""
        raw = np.asarray(self.predict_raw(X, **predict_params), dtype=float)
        if not np.isfinite(raw).all() or np.any(raw < 0):
            raise ValueError("Raw normDOC predictions must be finite and nonnegative for calibration")
        return self.factor * np.power(raw, self.exponent)
