"""Pronósticos "en vivo": ajusta todos los modelos con lo jugado y predice los próximos partidos."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import simulate
from .config import TRAIN_LOOKBACK_SEASONS, UPPER, Hyper, hyper_for
from .data import outcome, relegated_teams, season_of
from .ledger import match_id
from .models.dixon_coles import DixonColes
from .models.features import build_features
from .models.logit import LogitForecaster

COMPONENTS = ["elo", "forma", "dixon_coles"]


def grid4(M: np.ndarray) -> np.ndarray:
    """Reduce la matriz de marcadores a la del pleno al 15: 0, 1, 2 o M (3 o más) goles por equipo."""
    G = np.zeros((4, 4))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            G[min(i, 3), min(j, 3)] += M[i, j]
    return G


def forecast_fixtures(df: pd.DataFrame, fixtures: pd.DataFrame, asof, hyper: Hyper | None = None,
                      n_sims: int = 20000, with_season: bool = True, with_grid: bool = False) -> dict:
    """Devuelve {pronosticador: {"probs": {id: [p1, px, p2]}, "extras": {...}}} para una liga.

    `df` son todos los partidos (jugados y por jugar, todas las ligas); `fixtures`, las filas a predecir.
    Si la liga es una segunda división, `df` debe traer también su liga de arriba: los modelos
    logísticos se entrenan solo con la segunda y los recién descendidos reciben su a priori.
    """
    asof = pd.Timestamp(asof)
    league = fixtures.league.iloc[0]
    hyper = hyper or hyper_for(league)
    season = season_of(asof)
    df = df.sort_values(["date", "league", "home"])
    feats = build_features(df, hyper)
    known = df.hg.notna() & (df.date < asof)
    train = (known & (df.season >= season - TRAIN_LOOKBACK_SEASONS)).values
    if league in UPPER:
        train = train & (df.league == league).values
    y = outcome(df.hg.fillna(0), df.ag.fillna(0))
    ids = [match_id(h, a) for h, a in zip(fixtures.home, fixtures.away)]
    X = feats.loc[fixtures.index]

    out = {}
    for name in ("elo", "forma"):
        model = LogitForecaster(name).fit(feats[train], y[train])
        out[name] = {"probs": dict(zip(ids, model.predict(X).tolist()))}
    out["elo"]["extras"] = {"elo": {t: round(float(r), 1) for t, r in
                                    list(zip(fixtures.home, X.elo_home)) + list(zip(fixtures.away, X.elo_away))}}

    in_league = train & (df.league == league).values
    freq = (np.bincount(y[in_league], minlength=3) / in_league.sum()).tolist()
    out["base"] = {"probs": {i: freq for i in ids}}

    dc = DixonColes(hyper).fit(df[(df.league == league) & known], asof=asof, with_cov=True,
                               relegated=relegated_teams(df, league, season))
    per_match = {}
    for i, h, a in zip(ids, fixtures.home, fixtures.away):
        M = dc.score_matrix(h, a)
        lh, la = dc.rates(h, a)
        top = np.dstack(np.unravel_index(np.argsort(-M, axis=None)[:3], M.shape))[0]
        per_match[i] = {"xg_home": round(lh, 2), "xg_away": round(la, 2),
                        "top_scores": [{"score": f"{x}-{y_}", "p": round(float(M[x, y_]), 4)} for x, y_ in top]}
        if with_grid:
            per_match[i]["grid"] = [[round(float(v), 5) for v in row] for row in grid4(M)]
    extras = {"per_match": per_match, "bands": simulate.matchday_bands(dc, fixtures, n_sims=n_sims),
              "params": {"home_advantage": round(float(np.exp(dc.home)), 3), "rho": round(dc.rho, 3),
                         "strengths": {t: {"attack": round(float(np.exp(dc.att[j])), 3),
                                           "defence": round(float(np.exp(-dc.dfn[j])), 3)}
                                       for t, j in dc.index.items()}}}
    if with_season:
        cur = df[(df.league == league) & (df.season == season)]
        table = simulate.season(dc, cur[cur.hg.notna() & (cur.date < asof)], cur[cur.hg.isna()])
        extras["season"] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "positions"}
                            for row in table]
    out["dixon_coles"] = {"probs": dict(zip(ids, dc.predict_many(fixtures).tolist())), "extras": extras}

    mean = np.mean([[out[m]["probs"][i] for i in ids] for m in COMPONENTS], axis=0)
    out["media"] = {"probs": dict(zip(ids, mean.tolist()))}
    return out
