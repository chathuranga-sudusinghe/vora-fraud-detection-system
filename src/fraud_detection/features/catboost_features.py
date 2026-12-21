"""Expose the CatBoost transformer under its previous serialized name."""

from vora_fds.features.catboost_features import CatBoostFeatureTransformer

__all__ = ["CatBoostFeatureTransformer"]
