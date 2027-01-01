"""Modelo de goles de Dixon y Coles (1997).

Los goles del local siguen una Poisson de media
    lambda_local = exp(mu + ventaja_campo + ataque[local] - defensa[visitante])
y los del visitante
    lambda_visit = exp(mu + ataque[visitante] - defensa[local]).

Tres añadidos sobre la Poisson básica:
  1. Olvido: un partido pesa exp(-xi * días) -> manda lo reciente.
  2. Corrección `rho` para los marcadores bajos (0-0, 1-0, 0-1, 1-1), que la
     Poisson independiente estima mal.
  3. Penalización ridge hacia un valor a priori: con pocos partidos, un equipo
     no se aleja mucho de la media (los recién ascendidos, de una media algo peor).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

from ..config import HYPER, Hyper
from ..data import season_of

MAX_GOALS = 10


def tau(x, y, lh, la, rho):
    """Factor de corrección de Dixon-Coles para marcadores bajos."""
    x, y = np.asarray(x), np.asarray(y)
    t = np.ones(np.broadcast(x, y, lh, la).shape)
    t = np.where((x == 0) & (y == 0), 1 - lh * la * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lh * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + la * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return np.clip(t, 1e-6, None)


class DixonColes:
    def __init__(self, hyper: Hyper = HYPER):
        self.hyper = hyper
        self.teams: list[str] = []
        self.index: dict[str, int] = {}
        self.mu = 0.3
        self.home = 0.2
        self.rho = 0.0
        self.att = np.zeros(0)
        self.dfn = np.zeros(0)
        self.cov = None  # covarianza aproximada de (mu, home, att, dfn), para simular con incertidumbre

    # ------------------------------------------------------------------ ajuste
    def fit(self, df: pd.DataFrame, asof, warm: "DixonColes | None" = None, with_cov: bool = False,
            relegated=frozenset()) -> "DixonColes":
        """Ajusta con los partidos jugados de UNA liga anteriores a `asof`.

        `relegated`: equipos que la temporada pasada jugaron en la liga de arriba. Solo importa en
        una segunda división: si son nuevos aquí, parten de +dc_relegated en vez de -dc_promoted.
        """
        hp = self.hyper
        asof = pd.Timestamp(asof)
        d = df[(df.date < asof) & (df.date >= asof - pd.Timedelta(days=hp.dc_window_days)) & df.hg.notna()]
        self.teams = sorted(set(d.home) | set(d.away))
        self.index = {t: i for i, t in enumerate(self.teams)}
        n = len(self.teams)
        h = d.home.map(self.index).values
        a = d.away.map(self.index).values
        x = d.hg.values.astype(float)
        y = d.ag.values.astype(float)
        w = np.exp(-hp.dc_xi * (asof - d.date).dt.days.values)

        # a priori: 0 para quien ya estaba la temporada pasada; -dc_promoted para los recién llegados
        season_start = pd.Timestamp(year=season_of(asof), month=7, day=1)
        before = d[d.date < season_start]
        veterans = set(before.home) | set(before.away)
        prior = np.array([0.0 if t in veterans else (hp.dc_relegated if t in relegated else -hp.dc_promoted)
                          for t in self.teams])

        theta0 = np.zeros(2 + 2 * n)
        theta0[0] = np.log(max((w * (x + y)).sum() / (2 * w.sum()), 0.1))
        theta0[1] = 0.2
        theta0[2:2 + n] = prior
        theta0[2 + n:] = prior
        if warm is not None and warm.teams:
            theta0[0], theta0[1] = warm.mu, warm.home
            for t, i in self.index.items():
                j = warm.index.get(t)
                if j is not None:
                    theta0[2 + i], theta0[2 + n + i] = warm.att[j], warm.dfn[j]

        def fun(theta):
            mu, home = theta[0], theta[1]
            att, dfn = theta[2:2 + n], theta[2 + n:]
            lh = np.exp(mu + home + att[h] - dfn[a])
            la = np.exp(mu + att[a] - dfn[h])
            f = (w * (lh - x * np.log(lh) + la - y * np.log(la))).sum()
            f += hp.dc_ridge * (((att - prior) ** 2).sum() + ((dfn - prior) ** 2).sum())
            gh, ga = w * (lh - x), w * (la - y)
            g = np.empty_like(theta)
            g[0] = gh.sum() + ga.sum()
            g[1] = gh.sum()
            g[2:2 + n] = np.bincount(h, gh, n) + np.bincount(a, ga, n) + 2 * hp.dc_ridge * (att - prior)
            g[2 + n:] = -np.bincount(a, gh, n) - np.bincount(h, ga, n) + 2 * hp.dc_ridge * (dfn - prior)
            return f, g

        res = minimize(fun, theta0, jac=True, method="L-BFGS-B")
        th = res.x
        self.mu, self.home = float(th[0]), float(th[1])
        self.att, self.dfn = th[2:2 + n].copy(), th[2 + n:].copy()

        lh = np.exp(self.mu + self.home + self.att[h] - self.dfn[a])
        la = np.exp(self.mu + self.att[a] - self.dfn[h])
        low = (x <= 1) & (y <= 1)  # rho solo afecta a estos marcadores
        if low.any():
            def neg(rho):
                return -(w[low] * np.log(tau(x[low], y[low], lh[low], la[low], rho))).sum()
            self.rho = float(minimize_scalar(neg, bounds=(-0.2, 0.2), method="bounded").x)

        if with_cov:
            # Hessiano de la verosimilitud penalizada: X' diag(w*lambda) X + 2*ridge*I
            m = len(d)
            X = np.zeros((2 * m, 2 + 2 * n))
            r = np.arange(m)
            X[r, 0] = 1; X[r, 1] = 1; X[r, 2 + h] = 1; X[r, 2 + n + a] = -1
            X[m + r, 0] = 1; X[m + r, 2 + a] = 1; X[m + r, 2 + n + h] = -1
            wl = np.concatenate([w * lh, w * la])
            H = (X * wl[:, None]).T @ X
            H[2:, 2:] += 2 * hp.dc_ridge * np.eye(2 * n)
            self.cov = np.linalg.inv(H)
        return self

    # ------------------------------------------------------------- predicción
    def strengths(self, team: str) -> tuple[float, float]:
        i = self.index.get(team)
        if i is None:  # equipo sin historia: se le supone recién ascendido
            return -self.hyper.dc_promoted, -self.hyper.dc_promoted
        return float(self.att[i]), float(self.dfn[i])

    def rates(self, home: str, away: str) -> tuple[float, float]:
        """Goles esperados de local y visitante."""
        ah, dh = self.strengths(home)
        aa, da = self.strengths(away)
        return float(np.exp(self.mu + self.home + ah - da)), float(np.exp(self.mu + aa - dh))

    def score_matrix(self, home: str, away: str) -> np.ndarray:
        """M[i, j] = probabilidad de que el partido acabe i-j."""
        lh, la = self.rates(home, away)
        g = np.arange(MAX_GOALS + 1)
        M = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
        gx, gy = np.meshgrid(g, g, indexing="ij")
        M = M * tau(gx, gy, lh, la, self.rho)
        return M / M.sum()

    def predict(self, home: str, away: str) -> np.ndarray:
        M = self.score_matrix(home, away)
        return np.array([np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum()])

    def predict_many(self, fixtures: pd.DataFrame) -> np.ndarray:
        return np.array([self.predict(h, a) for h, a in zip(fixtures.home, fixtures.away)])
