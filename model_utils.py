"""
Shared model utilities — must be importable by both the training script
and the inference app so that joblib can pickle/unpickle CalibratedWrapper.
"""
import numpy as np


class CalibratedWrapper:
    """XGBClassifier + IsotonicRegression calibrator.

    Drop-in replacement for any sklearn estimator with predict_proba.
    Storing both objects together means a single joblib.dump() call saves
    everything needed for inference.
    """

    def __init__(self, base_model, calibrator):
        self.base_model = base_model
        self.calibrator = calibrator

    def predict_proba(self, X):
        raw = self.base_model.predict_proba(X)[:, 1]
        calib = np.clip(self.calibrator.predict(raw), 0.0, 1.0)
        return np.column_stack([1.0 - calib, calib])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
