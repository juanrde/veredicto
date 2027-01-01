"""Columnas para el pleno al 15: las más probables y las de más valor esperado.

El premio se reparte entre acertantes, así que el valor de una columna es su probabilidad por lo que
cobraría: y eso depende de cuánta gente juegue lo mismo (porcentajes de LAE). Se calcula de forma
exacta sobre las 3^14 quinielas, suponiendo que la gente marca cada partido por separado.
Reparto de la recaudación: 7,5 % pleno (más bote), 16 % 14, 7,5 % 13, 12 y 11, 9 % 10 (si sale < 1 € no se paga).
"""
from __future__ import annotations

import numpy as np

M, S = 14, 3 ** 14
SHARE = {0: .16, 1: .075, 2: .075, 3: .075, 4: .09}


def outcomes(P) -> np.ndarray:
    w = np.ones(1)
    for p in np.asarray(P, float):
        w = np.multiply.outer(w, p).ravel()      # el partido 1 es el dígito más alto
    return w


def shells(f) -> list[np.ndarray]:
    """g[d][c] = suma de f en los resultados que difieren de c en exactamente d signos (d = 0..4)."""
    g = [f] + [np.zeros_like(f) for _ in range(4)]
    for i in range(M):
        g = [x.reshape(3 ** i, 3, -1) for x in g]
        g = [(g[d] + (g[d - 1].sum(1, keepdims=True) - g[d - 1] if d else 0)).ravel() for d in range(5)]
    return g


def shared(pot, lam):
    """Premio esperado para mí si los demás acertantes son Poisson(lam): pot * E[1/(1+K)]."""
    lam = np.maximum(lam, 1e-12)
    return pot * -np.expm1(-lam) / lam


def after_tax(x):
    """Gravamen del 20 % sobre lo que pase de 40.000 €."""
    return np.minimum(x, 40000) + .8 * np.maximum(x - 40000, 0)


def signs(c) -> str:
    return "".join("1X2"[(int(c) // 3 ** (M - 1 - i)) % 3] for i in range(M))


class Mercado:
    def __init__(self, crowd, crowd_grid, takings, jackpot, price=.75, rivals=1.0):
        n = takings / price * rivals   # rivals=2: el doble de acertantes de los previstos
        self.pay = []
        for d, lam in enumerate(shells(outcomes(crowd))):
            x = shared(SHARE[d] * takings, n * lam)
            self.pay.append(after_tax(np.where(x < 1, 0, x)))
        self.q, self.n, self.Q = outcomes(crowd), n, np.asarray(crowd_grid, float)
        self.pot15 = .075 * takings + jackpot

    def value(self, P, G):
        """(probabilidad de 14, valor de las categorías 10-14, mejor casilla del pleno y su valor)."""
        w, G = outcomes(P), np.asarray(G, float)
        low = sum(shells(w * pay)[d] for d, pay in enumerate(self.pay))
        v15 = np.stack([w * G.flat[k] * after_tax(shared(self.pot15, self.n * self.q * self.Q.flat[k])) for k in range(16)])
        return w, low, v15
