"""Reglas de puntuación para pronósticos probabilísticos 1X2.

Todas son "propias": la mejor estrategia para puntuar bien es decir la
probabilidad que de verdad crees. Menos es mejor en las tres.

P es una matriz (n_partidos, 3) con [p_local, p_empate, p_visitante] e
y un vector con el resultado: 0 local, 1 empate, 2 visitante.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def normalize(P) -> np.ndarray:
    P = np.asarray(P, dtype=float)
    return P / P.sum(axis=1, keepdims=True)


def devig(odds) -> np.ndarray:
    """Cuotas decimales -> probabilidades implícitas sin el margen de la casa.

    1/cuota suma más de 1 (ese exceso es el margen); se reparte proporcionalmente.
    """
    inv = 1.0 / np.asarray(odds, dtype=float)
    return inv / inv.sum(axis=1, keepdims=True)


def log_loss_each(P, y) -> np.ndarray:
    P = np.asarray(P, dtype=float)
    return -np.log(np.clip(P[np.arange(len(y)), y], EPS, 1.0))


def brier_each(P, y) -> np.ndarray:
    P = np.asarray(P, dtype=float)
    onehot = np.eye(3)[y]
    return ((P - onehot) ** 2).sum(axis=1)


def rps_each(P, y) -> np.ndarray:
    """Ranked Probability Score: como Brier, pero sabe que el empate está "entre" 1 y 2."""
    P = np.asarray(P, dtype=float)
    onehot = np.eye(3)[y]
    cum = np.cumsum(P, axis=1)[:, :2] - np.cumsum(onehot, axis=1)[:, :2]
    return (cum ** 2).sum(axis=1) / 2.0


def summary(P, y) -> dict:
    y = np.asarray(y)
    P = np.asarray(P, dtype=float)
    return {
        "n": int(len(y)),
        "log_loss": float(log_loss_each(P, y).mean()),
        "brier": float(brier_each(P, y).mean()),
        "rps": float(rps_each(P, y).mean()),
        "accuracy": float((P.argmax(axis=1) == y).mean()),
    }


def calibration_table(P, y, bins: int = 10) -> list[dict]:
    """Agrupa todas las probabilidades emitidas (los tres signos) por tramos.

    Un modelo calibrado cumple: de todas las veces que dijo ~70 %, ocurre ~70 %.
    """
    P = np.asarray(P, dtype=float)
    y = np.asarray(y)
    p = P.ravel()
    hit = np.eye(3)[y].ravel()
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            continue
        rows.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int(m.sum()),
                     "predicted": float(p[m].mean()), "observed": float(hit[m].mean())})
    return rows


def expected_calibration_error(table: list[dict]) -> float:
    n = sum(r["n"] for r in table)
    return float(sum(r["n"] * abs(r["predicted"] - r["observed"]) for r in table) / n)


def paired_bootstrap(loss_a, loss_b, n_boot: int = 4000, seed: int = 0) -> dict:
    """Diferencia media (a - b) con intervalo del 95 % remuestreando partidos.

    Negativo = `a` es mejor. Si el intervalo no contiene el 0, la diferencia es clara.
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi)}
