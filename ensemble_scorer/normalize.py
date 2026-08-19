# -*- coding: utf-8 -*-
"""
normalize.py — NaN-safe feature normalization for the ensemble scorer
======================================================================

Two independent concerns are handled here:

1. Orientation — every feature is flipped so that "higher == better".
   This makes the neural-net weights sign-consistent and the learned
   feature-importance directly interpretable (a positive weight always means
   "this score pushes the candidate up").

2. Scaling — map heterogeneous units (kcal/mol, logit, 0-1, Angstrom) onto a
   comparable footing.
     * ZScorer      : mean / std  (default; matches the per-cohort z-scoring
                      used by the Claude protein-binder workflow).
     * RobustZScorer : median / MAD (1.4826 x MAD) — resilient to outliers in
                      the small cohorts typical of protein design.

Both are NaN-safe: a column that is entirely missing is reduced to a constant
(0 after scaling) so it cannot break training; a partially-missing column is
imputed with the column median learned at fit time.
"""
from __future__ import annotations
import numpy as np


def orient_features(X: np.ndarray, higher_is_better) -> np.ndarray:
    """Return a copy of X with each column flipped so higher == better."""
    X = np.asarray(X, dtype=float).copy()
    for j, hib in enumerate(higher_is_better):
        if not hib:
            X[:, j] = -X[:, j]
    return X


class Scaler:
    """Base scaler. Stores center/scale/fill; NaN-safe by construction."""
    kind = "base"

    def __init__(self):
        self.center = None
        self.scale = None
        self.fill = None

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=float)
        self._compute(X)
        self.center = np.where(np.isnan(self.center), 0.0, np.asarray(self.center, float))
        # NaN-safe impute value per column = column median (0 if all NaN)
        fill = np.nanmedian(X, axis=0)
        self.fill = np.where(np.isnan(fill), 0.0, fill)
        return self

    def _compute(self, X: np.ndarray):
        raise NotImplementedError

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        X = np.where(np.isnan(X), self.fill, X)
        center = np.where(np.isnan(self.center), 0.0, np.asarray(self.center, float))
        scale = np.where(np.isnan(self.scale), 1.0, np.abs(np.asarray(self.scale, float)))
        scale = np.where(scale < 1e-9, 1.0, scale)
        return (X - center) / scale

    def to_dict(self):
        return {"kind": self.kind,
                "center": np.asarray(self.center).tolist(),
                "scale": np.asarray(self.scale).tolist(),
                "fill": np.asarray(self.fill).tolist()}

    @classmethod
    def from_dict(cls, d):
        obj = cls()
        obj.center = np.asarray(d["center"], float)
        obj.scale = np.asarray(d["scale"], float)
        obj.fill = np.asarray(d["fill"], float)
        return obj


class ZScorer(Scaler):
    kind = "zscore"

    def _compute(self, X: np.ndarray):
        self.center = np.nanmean(X, axis=0)
        self.scale = np.nanstd(X, axis=0)


class RobustZScorer(Scaler):
    kind = "robust"

    def _compute(self, X: np.ndarray):
        self.center = np.nanmedian(X, axis=0)
        mad = np.nanmedian(np.abs(X - self.center), axis=0)
        self.scale = 1.4826 * mad


def make_scaler(kind: str = "zscore") -> Scaler:
    return {"zscore": ZScorer, "robust": RobustZScorer}.get(kind, ZScorer)()
