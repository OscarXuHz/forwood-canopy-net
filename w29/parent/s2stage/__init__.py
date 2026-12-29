"""Frozen S2 deployment. Heights and diameters are metres. No training data lookup."""
from .api import configure, load, predict, predict_arrays, profile
__all__ = ['configure', 'load', 'predict', 'predict_arrays', 'profile']
