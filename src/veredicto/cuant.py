"""Pronosticador `cuant`: cuotas media y mejor de las casas, sin margen, recalibradas con una logística.

Los coeficientes (modelos/cuant.json) salen de 47.694 partidos de 13 ligas europeas; ver
scripts/laboratorio_cuant.py. El margen se quita con el método de la potencia: se busca k tal
que la suma de (1/cuota)^k sea 1, lo que corrige el sesgo favorito-sorpresa.
También llama a cpp/cobertura.cpp para elegir las N columnas que más probabilidad de 12+ cubren.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA, ROOT


def devig_power(odds) -> np.ndarray:
    inv = 1 / np.asarray(odds, dtype=float)
    lo, hi = np.full(len(inv), 0.5), np.full(len(inv), 2.0)
    for _ in range(50):
        k = (lo + hi) / 2
        big = (inv ** k[:, None]).sum(axis=1) > 1
        lo, hi = np.where(big, k, lo), np.where(big, hi, k)
    q = inv ** k[:, None]
    return q / q.sum(axis=1, keepdims=True)


def predict(avg_odds, max_odds) -> np.ndarray:
    mod = json.loads((ROOT / "modelos/cuant.json").read_text(encoding="utf-8"))

    def ratios(p):
        return np.c_[np.log(p[:, 0] / p[:, 1]), np.log(p[:, 2] / p[:, 1])]

    X = np.c_[ratios(devig_power(avg_odds)), ratios(devig_power(max_odds))]
    z = X @ np.array(mod["coef"]).T + np.array(mod["intercept"])
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def fixture_probs(matches: list[dict], path: Path = DATA / "fd/fixtures.csv") -> np.ndarray:
    fx = pd.read_csv(path, encoding="utf-8-sig").set_index(["Div", "HomeTeam", "AwayTeam"])
    rows = fx.loc[[(m["league"], m["home"], m["away"]) for m in matches]]
    return predict(rows[["AvgH", "AvgD", "AvgA"]].values, rows[["MaxH", "MaxD", "MaxA"]].values)


def coverage(P, n: int = 1000) -> dict:
    """Las n columnas elegidas, en orden, y la probabilidad acumulada de que alguna llegue a 12."""
    gpp = shutil.which("g++")
    if not gpp:
        raise RuntimeError("Hace falta un compilador de C++ (g++) para el optimizador de columnas.")
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "cobertura"
        subprocess.run([gpp, "-O3", str(ROOT / "cpp/cobertura.cpp"), "-o", str(exe)], check=True)
        text = " ".join(f"{v:.8f}" for v in np.asarray(P).ravel()) + " -\n"
        out = subprocess.run([str(exe), str(n)], input=text, capture_output=True, text=True, check=True).stdout
    rows = [line.split() for line in out.splitlines()]
    return {"columnas": [r[0] for r in rows], "p12": [round(float(r[1]), 5) for r in rows]}
