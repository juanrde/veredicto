"""Backtest "walk-forward": cada pronóstico usa solo lo que se sabía antes del partido.

- Dixon-Coles se reajusta cada jornada con los partidos anteriores.
- Los modelos logísticos (elo, forma) se entrenan una vez por temporada con las
  temporadas previas; sus variables se calculan partido a partido sin mirar al futuro.
- `media` es la media simple de elo, forma y dixon_coles.
- `mercado` son las probabilidades implícitas en las cuotas (sin margen).
- `base` repite siempre las frecuencias históricas de 1, X y 2 de esa liga.
"""
from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from . import scoring
from .config import ALL_LEAGUES, HYPER, TEST_SEASONS, TRAIN_LOOKBACK_SEASONS, VALIDATION_SEASONS, Hyper
from .data import outcome, relegated_teams, season_of
from .models.dixon_coles import DixonColes
from .models.features import FEATURE_LABELS, build_features
from .models.logit import LogitForecaster

MODELS = ["base", "elo", "forma", "dixon_coles", "media", "mercado"]
COMPONENTS = ["elo", "forma", "dixon_coles"]
LABELS = {"base": "Frecuencias históricas", "elo": "Elo", "forma": "Logit de forma",
          "dixon_coles": "Dixon-Coles", "media": "Media de los tres", "mercado": "Casas de apuestas"}
REFIT_EVERY_DAYS = 3


def _cols(model: str) -> list[str]:
    return [f"{model}_{k}" for k in ("h", "d", "a")]


def logit_and_base_predictions(df: pd.DataFrame, feats: pd.DataFrame, seasons, with_importance=False):
    """Predicciones de base, elo y forma para las temporadas pedidas."""
    out = {m: np.full((len(df), 3), np.nan) for m in ("base", "elo", "forma")}
    importance = []
    y_all = outcome(df.hg.fillna(0), df.ag.fillna(0))
    has_result = df.hg.notna().values
    for s in seasons:
        train = has_result & (df.season.values < s) & (df.season.values >= s - TRAIN_LOOKBACK_SEASONS)
        test = df.season.values == s
        if not test.any() or not train.any():
            continue
        for name in ("elo", "forma"):
            model = LogitForecaster(name).fit(feats[train], y_all[train])
            out[name][test] = model.predict(feats[test])
            if with_importance and name == "forma":
                scored = test & has_result
                importance.append(model.permutation_importance(feats[scored], y_all[scored], seed=int(s)))
        for lg in df.league[test].unique():
            tr = train & (df.league.values == lg)
            freq = np.bincount(y_all[tr], minlength=3) / tr.sum()
            out["base"][test & (df.league.values == lg)] = freq
    return out, importance


def dixon_coles_predictions(df: pd.DataFrame, seasons, hyper: Hyper = HYPER, leagues=None) -> np.ndarray:
    out = np.full((len(df), 3), np.nan)
    pos = {idx: i for i, idx in enumerate(df.index)}
    for lg in (leagues if leagues is not None else df.league.unique()):
        league = df[df.league == lg]
        todo = league[league.season.isin(seasons)]
        model, last_fit = None, None
        for date, block in todo.groupby("date", sort=True):
            if last_fit is None or (date - last_fit).days >= REFIT_EVERY_DAYS:
                model = DixonColes(hyper).fit(league, asof=date, warm=model,
                                              relegated=relegated_teams(df, lg, season_of(date)))
                last_fit = date
            for idx, h, a in zip(block.index, block.home, block.away):
                out[pos[idx]] = model.predict(h, a)
    return out


def predict_all(df: pd.DataFrame, seasons, hyper: Hyper = HYPER, with_importance=False, only: str | None = None):
    """DataFrame con una fila por partido y las probabilidades de cada modelo.

    `only`: evalúa una sola liga (p. ej. "SP2"). El Elo y los descendidos se calculan con todo
    `df` (hace falta la liga de arriba), pero los modelos logísticos se entrenan solo con esa liga.
    """
    df = df.sort_values(["date", "league", "home"]).reset_index(drop=True)
    feats = build_features(df, hyper)
    dc = dixon_coles_predictions(df, seasons, hyper, leagues=[only] if only else None)
    if only:
        keep = (df.league == only).values
        df, feats, dc = df[keep].reset_index(drop=True), feats[keep].reset_index(drop=True), dc[keep]
    preds, importance = logit_and_base_predictions(df, feats, seasons, with_importance)
    preds["dixon_coles"] = dc
    preds["media"] = np.mean([preds[m] for m in COMPONENTS], axis=0)
    odds = df[["odds_h", "odds_d", "odds_a"]].values
    preds["mercado"] = scoring.devig(odds)
    out = df[["league", "season", "date", "home", "away", "hg", "ag"]].copy()
    for m in MODELS:
        out[_cols(m)] = preds[m]
    keep = out.season.isin(seasons) & out.hg.notna() & out[[c for m in MODELS for c in _cols(m)]].notna().all(axis=1)
    return out[keep].reset_index(drop=True), importance


def evaluate(preds: pd.DataFrame, importance=None) -> dict:
    y = outcome(preds.hg, preds.ag)
    P = {m: preds[_cols(m)].values for m in MODELS}
    losses = {m: scoring.log_loss_each(P[m], y) for m in MODELS}
    res = {
        "n_matches": int(len(preds)),
        "seasons": sorted(int(s) for s in preds.season.unique()),
        "leagues": {lg: ALL_LEAGUES[lg] for lg in sorted(preds.league.unique())},
        "labels": LABELS,
        "outcome_freq": [float(v) for v in np.bincount(y, minlength=3) / len(y)],
        "overall": {m: scoring.summary(P[m], y) for m in MODELS},
        "by_league": {}, "by_season": {},
        "vs_market": {m: scoring.paired_bootstrap(losses[m], losses["mercado"], seed=1) for m in MODELS if m != "mercado"},
        "vs_base": {m: scoring.paired_bootstrap(losses[m], losses["base"], seed=2) for m in MODELS if m != "base"},
        "media_vs_component": {m: scoring.paired_bootstrap(losses["media"], losses[m], seed=3) for m in COMPONENTS},
        "calibration": {}, "ece": {},
    }
    for lg in sorted(preds.league.unique()):
        k = (preds.league == lg).values
        res["by_league"][lg] = {m: scoring.summary(P[m][k], y[k]) for m in MODELS}
    for s in sorted(preds.season.unique()):
        k = (preds.season == s).values
        res["by_season"][str(int(s))] = {m: scoring.summary(P[m][k], y[k]) for m in MODELS}
    for m in MODELS:
        table = scoring.calibration_table(P[m], y, bins=10)
        res["calibration"][m] = table
        res["ece"][m] = scoring.expected_calibration_error(table)
    if importance:
        keys = importance[0].keys()
        res["permutation_importance"] = [
            {"feature": k, "label": FEATURE_LABELS[k], "log_loss_increase": float(np.mean([imp[k] for imp in importance]))}
            for k in keys]
        res["permutation_importance"].sort(key=lambda r: -r["log_loss_increase"])
    return res


def run(df: pd.DataFrame, seasons=TEST_SEASONS, hyper: Hyper = HYPER, only: str | None = None):
    preds, importance = predict_all(df, seasons, hyper, with_importance=True, only=only)
    result = evaluate(preds, importance)
    result["hyper"] = asdict(hyper)
    return preds, result


# --------------------------------------------------------------------------- ajuste de hiperparámetros
def tune(df: pd.DataFrame, seasons=VALIDATION_SEASONS, base: Hyper = HYPER, log=print) -> dict:
    """Búsqueda coordenada a coordenada en las temporadas de validación.

    Para cada hiperparámetro se prueban unos pocos valores dejando fijos los demás
    y se elige el de menor log-loss. Nunca se toca el periodo de prueba.
    """
    df = df.sort_values(["date", "league", "home"]).reset_index(drop=True)
    y_all = outcome(df.hg.fillna(0), df.ag.fillna(0))
    scored = (df.season.isin(seasons) & df.hg.notna()).values
    trace = []

    def elo_loss(h: Hyper) -> float:
        feats = build_features(df, h)
        preds, _ = logit_and_base_predictions(df, feats, seasons)
        return float(scoring.log_loss_each(preds["elo"][scored], y_all[scored]).mean())

    def dc_loss(h: Hyper) -> float:
        P = dixon_coles_predictions(df, seasons, h)
        return float(scoring.log_loss_each(P[scored], y_all[scored]).mean())

    grid = [
        ("elo_k", [10.0, 15.0, 20.0, 25.0, 30.0], elo_loss),
        ("elo_home", [40.0, 60.0, 80.0], elo_loss),
        ("elo_promoted_gap", [50.0, 100.0, 150.0], elo_loss),
        ("dc_xi", [0.001, 0.0015, 0.002, 0.003], dc_loss),
        ("dc_ridge", [0.5, 1.0, 2.0, 4.0], dc_loss),
        ("dc_promoted", [0.0, 0.1, 0.2, 0.3], dc_loss),
    ]
    best = base
    for name, values, loss_fn in grid:
        scores = []
        for v in values:
            loss = loss_fn(replace(best, **{name: v}))
            scores.append({"value": v, "log_loss": loss})
            log(f"  {name}={v:<7} log-loss {loss:.5f}")
        chosen = min(scores, key=lambda r: r["log_loss"])["value"]
        best = replace(best, **{name: chosen})
        trace.append({"param": name, "tried": scores, "chosen": chosen})
        log(f"-> {name} = {chosen}")
    return {"validation_seasons": list(seasons), "chosen": asdict(best), "trace": trace}


def tune_tier(df: pd.DataFrame, league: str, seasons=VALIDATION_SEASONS, base: Hyper = HYPER, log=print) -> dict:
    """Lo mismo que `tune`, para una segunda división y solo con lo que allí cambia.

    `df` debe traer la segunda y su liga de arriba. Se parte de los valores congelados de las
    grandes ligas y se prueban el trato a los descendidos y cuánto encoger el modelo de goles.
    """
    df = df.sort_values(["date", "league", "home"]).reset_index(drop=True)
    keep = (df.league == league).values
    sub = df[keep].reset_index(drop=True)
    y_all = outcome(df.hg.fillna(0), df.ag.fillna(0))
    scored = keep & (df.season.isin(seasons) & df.hg.notna()).values
    scored_sub = (sub.season.isin(seasons) & sub.hg.notna()).values

    def elo_loss(h: Hyper) -> float:
        feats = build_features(df, h)[keep].reset_index(drop=True)
        preds, _ = logit_and_base_predictions(sub, feats, seasons)
        return float(scoring.log_loss_each(preds["elo"][scored_sub], y_all[keep][scored_sub]).mean())

    def dc_loss(h: Hyper) -> float:
        P = dixon_coles_predictions(df, seasons, h, leagues=[league])
        return float(scoring.log_loss_each(P[scored], y_all[scored]).mean())

    grid = [
        ("elo_relegated_gap", [0.0, 50.0, 100.0, 150.0], elo_loss),
        ("dc_ridge", [2.0, 4.0, 8.0, 12.0, 16.0], dc_loss),
        ("dc_promoted", [0.0, 0.1, 0.2, 0.3], dc_loss),
        ("dc_relegated", [0.0, 0.1, 0.2, 0.3, 0.4], dc_loss),
    ]
    best, trace = base, []
    for name, values, loss_fn in grid:
        scores = []
        for v in values:
            loss = loss_fn(replace(best, **{name: v}))
            scores.append({"value": v, "log_loss": loss})
            log(f"  {name}={v:<7} log-loss {loss:.5f}")
        chosen = min(scores, key=lambda r: r["log_loss"])["value"]
        best = replace(best, **{name: chosen})
        trace.append({"param": name, "tried": scores, "chosen": chosen})
        log(f"-> {name} = {chosen}")
    return {"league": league, "validation_seasons": list(seasons), "chosen": asdict(best), "trace": trace,
            "frozen_start": {"dc_loss": dc_loss(base), "elo_loss": elo_loss(base)},
            "final": {"dc_loss": dc_loss(best), "elo_loss": elo_loss(best)}}
