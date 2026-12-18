"""Simulaciones Monte Carlo sobre el modelo de goles.

- `matchday_bands`: juega una jornada miles de veces y devuelve bandas del 90 %
  para cosas comprobables en una semana (goles totales, victorias locales...).
- `season`: juega lo que queda de liga miles de veces y devuelve probabilidades
  de título, top 4 y descenso, con bandas del 90 % de puntos finales.

En cada simulación se sortean también las fuerzas de los equipos alrededor de
su estimación (usando la covarianza del ajuste): con media liga jugada nadie sabe
exactamente lo bueno que es cada equipo, y sin eso las probabilidades salen
demasiado seguras.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models.dixon_coles import DixonColes, tau


def _draw_rates(model: DixonColes, home, away, n_sims: int, rng, uncertainty: bool):
    """Matrices (n_sims, n_partidos) con los goles esperados de local y visitante."""
    n = len(model.teams)
    base = np.concatenate([[model.mu, model.home], model.att, model.dfn])
    if uncertainty and model.cov is not None:
        L = np.linalg.cholesky(model.cov + 1e-10 * np.eye(len(base)))
        theta = base + rng.standard_normal((n_sims, len(base))) @ L.T
    else:
        theta = np.repeat(base[None, :], n_sims, axis=0)
    hi = np.array([model.index[t] for t in home])
    ai = np.array([model.index[t] for t in away])
    mu, hadv = theta[:, [0]], theta[:, [1]]
    att, dfn = theta[:, 2:2 + n], theta[:, 2 + n:]
    lh = np.exp(mu + hadv + att[:, hi] - dfn[:, ai])
    la = np.exp(mu + att[:, ai] - dfn[:, hi])
    return lh, la


def _sample_scores(lh, la, rho, rng):
    """Marcadores con la corrección de Dixon-Coles, por aceptación-rechazo."""
    hg = np.zeros(lh.shape, dtype=int)
    ag = np.zeros(lh.shape, dtype=int)
    todo = np.ones(lh.shape, dtype=bool)
    tmax = np.maximum.reduce([1 - lh * la * rho, 1 + lh * rho, 1 + la * rho, np.full(lh.shape, 1 - rho), np.ones(lh.shape)])
    while todo.any():
        x = rng.poisson(lh[todo])
        y = rng.poisson(la[todo])
        accept = rng.random(x.shape) < tau(x, y, lh[todo], la[todo], rho) / tmax[todo]
        where = np.argwhere(todo)[accept]
        hg[where[:, 0], where[:, 1]] = x[accept]
        ag[where[:, 0], where[:, 1]] = y[accept]
        todo[where[:, 0], where[:, 1]] = False
    return hg, ag


def _band(values) -> dict:
    lo, mid, hi = np.percentile(values, [5, 50, 95])
    return {"p05": float(lo), "p50": float(mid), "p95": float(hi), "mean": float(np.mean(values))}


def matchday_bands(model: DixonColes, fixtures: pd.DataFrame, n_sims: int = 20000, seed: int = 17,
                   uncertainty: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    lh, la = _draw_rates(model, fixtures.home, fixtures.away, n_sims, rng, uncertainty)
    hg, ag = _sample_scores(lh, la, model.rho, rng)
    return {
        "n_sims": n_sims,
        "total_goals": _band((hg + ag).sum(axis=1)),
        "home_wins": _band((hg > ag).sum(axis=1)),
        "draws": _band((hg == ag).sum(axis=1)),
        "away_wins": _band((hg < ag).sum(axis=1)),
        "over_2_5": _band(((hg + ag) > 2).sum(axis=1)),
    }


def season(model: DixonColes, played: pd.DataFrame, remaining: pd.DataFrame, n_sims: int = 10000,
           seed: int = 7, uncertainty: bool = True) -> list[dict]:
    """Simula el resto de la temporada. Desempates: enfrentamientos directos, golaverage general, goles."""
    rng = np.random.default_rng(seed)
    teams = sorted(set(played.home) | set(played.away) | set(remaining.home) | set(remaining.away))
    ti = {t: i for i, t in enumerate(teams)}
    T = len(teams)
    pts0, gf0, ga0 = np.zeros(T), np.zeros(T), np.zeros(T)
    known = {}
    for h, a, x, y in zip(played.home, played.away, played.hg.astype(int), played.ag.astype(int)):
        i, j = ti[h], ti[a]
        gf0[i] += x; ga0[i] += y; gf0[j] += y; ga0[j] += x
        pts0[i] += 3 * (x > y) + (x == y); pts0[j] += 3 * (y > x) + (x == y)
        known[(i, j)] = (x, y)
    hi = np.array([ti[t] for t in remaining.home])
    ai = np.array([ti[t] for t in remaining.away])
    lh, la = _draw_rates(model, remaining.home, remaining.away, n_sims, rng, uncertainty)
    HG, AG = _sample_scores(lh, la, model.rho, rng)

    positions = np.zeros((T, T))
    points = np.zeros((n_sims, T))
    for s in range(n_sims):
        pts, gf, ga = pts0.copy(), gf0.copy(), ga0.copy()
        x, y = HG[s], AG[s]
        np.add.at(pts, hi, 3 * (x > y) + (x == y)); np.add.at(pts, ai, 3 * (y > x) + (x == y))
        np.add.at(gf, hi, x); np.add.at(ga, hi, y); np.add.at(gf, ai, y); np.add.at(ga, ai, x)
        results = dict(known)
        results.update({(hi[k], ai[k]): (x[k], y[k]) for k in range(len(hi))})
        order = sorted(range(T), key=lambda i: -pts[i])
        final, k = [], 0
        while k < T:
            group = [order[k]]
            while k + len(group) < T and pts[order[k + len(group)]] == pts[order[k]]:
                group.append(order[k + len(group)])
            if len(group) > 1:
                hp, hd = dict.fromkeys(group, 0), dict.fromkeys(group, 0)
                for i in group:
                    for j in group:
                        if i != j and (i, j) in results:
                            a_, b_ = results[(i, j)]
                            hp[i] += 3 * (a_ > b_) + (a_ == b_); hp[j] += 3 * (b_ > a_) + (a_ == b_)
                            hd[i] += a_ - b_; hd[j] += b_ - a_
                group.sort(key=lambda i: (-hp[i], -hd[i], -(gf[i] - ga[i]), -gf[i], rng.random()))
            final += group
            k += len(group)
        for pos, i in enumerate(final):
            positions[i, pos] += 1
        points[s] = pts
    prob = positions / n_sims
    out = []
    for t, i in ti.items():
        lo, hi_ = np.percentile(points[:, i], [5, 95])
        out.append({"team": t, "points_now": int(pts0[i]), "played": int(((played.home == t) | (played.away == t)).sum()),
                    "exp_points": float(points[:, i].mean()), "points_p05": float(lo), "points_p95": float(hi_),
                    "p_title": float(prob[i, 0]), "p_top4": float(prob[i, :4].sum()),
                    "p_relegation": float(prob[i, -3:].sum()), "positions": [float(v) for v in prob[i]]})
    return sorted(out, key=lambda r: -r["exp_points"])
