"""Dos pronosticadores por regresión logística multinomial.

- `elo`:   solo la diferencia de Elo.
- `forma`: diferencia de Elo + rachas recientes de puntos y goles.

La regresión logística convierte una puntuación (suma ponderada de variables)
en tres probabilidades que suman 1: local, empate, visitante.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES

MODEL_FEATURES = {"elo": ["elo_diff"], "forma": FEATURES}


class LogitForecaster:
    def __init__(self, name: str):
        self.name = name
        self.features = MODEL_FEATURES[name]
        self.pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LogitForecaster":
        self.pipe.fit(X[self.features].values, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(X[self.features].values)  # columnas en orden 0,1,2

    def permutation_importance(self, X: pd.DataFrame, y: np.ndarray, repeats: int = 20, seed: int = 0) -> dict:
        """Importancia por permutación: desordenas una columna y miras cuánto empeora el modelo.

        Devuelve, por variable, el aumento medio de log-loss al romperla.
        """
        rng = np.random.default_rng(seed)
        Xv = X[self.features].values.copy()
        idx = np.arange(len(y))

        def loss(M):
            return float(-np.log(np.clip(self.pipe.predict_proba(M)[idx, y], 1e-12, 1)).mean())

        base = loss(Xv)
        out = {}
        for j, name in enumerate(self.features):
            drops = []
            for _ in range(repeats):
                Xp = Xv.copy()
                Xp[:, j] = rng.permutation(Xp[:, j])
                drops.append(loss(Xp) - base)
            out[name] = float(np.mean(drops))
        return out
