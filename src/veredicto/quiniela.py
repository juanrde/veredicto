"""La Quiniela: 14 signos (1, X, 2) y un pleno al 15.

Cómo funciona el juego (Loterías y Apuestas del Estado):

  - El boleto trae 15 partidos, casi siempre de Primera y Segunda. En los 14 primeros se marca
    1 (gana el local), X (empate) o 2 (gana el visitante).
  - El partido 15 es el "pleno al 15": se marca cuántos goles mete cada equipo, 0, 1, 2 o M
    (3 o más).
  - Cada apuesta (una columna) cuesta 0,75 € y hay que jugar al menos dos. Un doble o un triple
    en un partido multiplica las apuestas por 2 o por 3.
  - Hay premio desde 10 aciertos. A premios va el 55 % de lo recaudado y se reparte entre los
    acertantes: no se juega contra una casa de apuestas, sino contra el resto de la gente.

Este módulo lee un boleto (`quinielas/*.json`), pide los pronósticos a los mismos modelos de las
rondas de liga (ajustados con Segunda para los partidos de Segunda) y sella la ronda en el libro.
No recomienda apostar: dice qué probabilidad le da cada pronosticador a cada signo, y después se
comprueba quién afinó más.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, ledger, scoring
from .config import ALL_LEAGUES, LEAGUES, LEDGER, UPPER, display
from .forecast import forecast_fixtures

SIGNS = "1X2"
GOALS = ("0", "1", "2", "M")
PRICE = 0.75                       # euros por apuesta
PRIZE_SHARE = 0.55                 # parte de la recaudación que vuelve en premios
CATEGORIES = {14: "1ª (14 aciertos)", 13: "2ª (13)", 12: "3ª (12)", 11: "4ª (11)", 10: "5ª (10)"}
NOTES = {
    "base": "Frecuencias históricas de 1, X y 2 en cada liga",
    "elo": "Regresión logística sobre la diferencia de Elo",
    "forma": "Regresión logística: Elo + rachas de puntos y goles",
    "dixon_coles": "Modelo de goles Poisson con olvido",
    "media": "Media simple de elo, forma y dixon_coles",
}


# --------------------------------------------------------------------------- cuentas de quiniela
def column(P) -> str:
    """El signo más probable de cada partido, en el orden del boleto."""
    return "".join(SIGNS[int(i)] for i in np.asarray(P).argmax(axis=1))


def hits_distribution(p_hit) -> list[float]:
    """Probabilidad de acertar 0, 1, ..., n signos si el partido i se acierta con probabilidad p_hit[i].

    Es una binomial de Poisson: se calcula añadiendo los partidos de uno en uno.
    """
    dist = np.array([1.0])
    for p in p_hit:
        dist = np.append(dist * (1 - p), 0.0) + np.append(0.0, dist * p)
    return dist.tolist()


def hits_summary(p_hit) -> dict:
    dist = np.array(hits_distribution(p_hit))
    n = len(p_hit)
    return {"expected": round(float(np.dot(dist, np.arange(n + 1))), 3),
            "p_10_or_more": round(float(dist[10:].sum()), 5) if n >= 10 else 0.0,
            "p_all": round(float(dist[-1]), 8),
            "dist": [round(float(v), 6) for v in dist]}


def pleno_from_marginals(home, away) -> np.ndarray:
    """Rejilla 4x4 del pleno a partir de los goles de cada equipo por separado (se suponen independientes)."""
    h, a = np.asarray(home, dtype=float), np.asarray(away, dtype=float)
    return np.outer(h / h.sum(), a / a.sum())


def pleno_block(grid, origin: str) -> dict:
    g = np.asarray(grid, dtype=float)
    g = g / g.sum()
    i, j = np.unravel_index(int(g.argmax()), g.shape)
    return {"grid": [[round(float(v), 5) for v in row] for row in g],
            "home": [round(float(v), 4) for v in g.sum(axis=1)], "away": [round(float(v), 4) for v in g.sum(axis=0)],
            "pick": f"{GOALS[i]}-{GOALS[j]}", "p_pick": round(float(g[i, j]), 4), "origin": origin}


def category(hits: int, pleno_hit) -> str:
    if hits == 14 and pleno_hit:
        return "Pleno al 15"
    return CATEGORIES.get(hits, "sin premio")


# --------------------------------------------------------------------------- boleto
def load_boleto(path) -> dict:
    boleto = json.loads(Path(path).read_text(encoding="utf-8"))
    if len(boleto["partidos"]) != 14:
        raise ValueError("Un boleto de La Quiniela tiene 14 partidos más el pleno al 15.")
    return boleto


def boleto_fixtures(df: pd.DataFrame, boleto: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Busca en `df` los 14 partidos (con su número `n`) y el del pleno al 15, todos sin jugar."""
    season = data.season_of(boleto["fecha"])
    pending = df[(df.season == season) & df.hg.isna()]

    def find(lg, home, away):
        row = pending[(pending.league == lg) & (pending.home == home) & (pending.away == away)]
        if len(row) != 1:
            raise ValueError(f"No encuentro {home} - {away} ({lg}) entre los partidos pendientes. "
                             "Prueba `veredicto update`.")
        return row.iloc[0]

    rows = [find(*m) for m in boleto["partidos"]]
    fx = pd.DataFrame(rows)
    fx["n"] = range(1, 15)
    return fx, find(*boleto["pleno15"])


# --------------------------------------------------------------------------- pronósticos
def forecast(df: pd.DataFrame, fx: pd.DataFrame, pleno: pd.Series, asof, boleto: dict, n_sims: int = 20000) -> dict:
    """{pronosticador: {"probs", "kind", "note", "extras"}} para los 14 partidos y el pleno.

    Cada liga se pronostica con su propio ajuste: las de Primera, exactamente igual que en las
    rondas de liga; las de Segunda, con los datos de Segunda (y Primera, para los descendidos).
    """
    every = pd.concat([fx, pleno.to_frame().T])
    ids14 = [ledger.match_id(h, a) for h, a in zip(fx.home, fx.away)]
    pleno_id = ledger.match_id(pleno.home, pleno.away)
    by_league = {}
    for lg, rows in every.groupby("league"):
        scope = df[df.league.isin(LEAGUES)] if lg in LEAGUES else df[df.league.isin([lg, UPPER[lg]])]
        by_league[lg] = forecast_fixtures(scope, scope.loc[rows.index], asof, n_sims=n_sims,
                                          with_season=False, with_grid=True)
    league_of = dict(zip(ids14 + [pleno_id], list(fx.league) + [pleno.league]))

    def probs(name, i):
        return by_league[league_of[i]][name]["probs"][i]

    dc_match = {i: by_league[league_of[i]]["dixon_coles"]["extras"]["per_match"][i] for i in ids14 + [pleno_id]}
    dc_pleno = pleno_block(dc_match[pleno_id]["grid"], "modelo de goles")
    out = {}
    for name in ("base", "elo", "forma", "dixon_coles", "media"):
        out[name] = {"probs": {i: probs(name, i) for i in ids14}, "kind": "modelo", "note": NOTES[name],
                     "extras": {"quiniela": {"pleno_1x2": [round(float(v), 6) for v in probs(name, pleno_id)]}}}
    out["dixon_coles"]["extras"]["per_match"] = {i: {k: v for k, v in m.items() if k != "grid"} for i, m in dc_match.items()}
    out["dixon_coles"]["extras"]["params"] = {lg: f["dixon_coles"]["extras"]["params"] for lg, f in by_league.items()}
    out["dixon_coles"]["extras"]["quiniela"]["pleno15"] = dc_pleno
    out["media"]["extras"]["quiniela"]["pleno15"] = {**dc_pleno, "origin": "el del modelo de goles (los otros dos no dan marcadores)"}
    out["elo"]["extras"]["elo"] = {t: r for f in by_league.values() for t, r in f["elo"]["extras"]["elo"].items()}

    refs = boleto.get("referencias") or {}
    odds = fx[["odds_h", "odds_d", "odds_a"]].astype(float).values
    if np.isfinite(odds).all():
        market = scoring.devig(odds)
        out["mercado"] = {"probs": dict(zip(ids14, market.tolist())), "kind": "referencia",
                          "note": refs.get("mercado", {}).get("nota", "Cuotas medias de las casas de apuestas, sin su margen"),
                          "extras": {"quiniela": {}}}
        cp = refs.get("mercado", {}).get("pleno15")
        if cp:
            out["mercado"]["extras"]["quiniela"]["pleno15"] = pleno_block(
                pleno_from_marginals(cp["home"], cp["away"]), "goles de cada equipo por separado")
    lae = refs.get("lae")
    if lae:
        P = {i: lae["signos"][str(n)] for i, n in zip(ids14, fx.n)}
        out["lae"] = {"probs": P, "kind": "referencia", "note": lae.get("nota", "Porcentaje de apuestas de los quinielistas"),
                      "extras": {"quiniela": {}}}
        if lae.get("pleno15"):
            out["lae"]["extras"]["quiniela"]["pleno15"] = pleno_block(
                pleno_from_marginals(lae["pleno15"]["home"], lae["pleno15"]["away"]), "goles de cada equipo por separado")

    market = np.array([out["mercado"]["probs"][i] for i in ids14]) if "mercado" in out else None
    for fc in out.values():
        P = np.array([fc["probs"][i] for i in ids14], dtype=float)
        P = P / P.sum(axis=1, keepdims=True)
        q = fc["extras"]["quiniela"]
        q["column"] = column(P)
        q["hits"] = hits_summary(P.max(axis=1))
        if market is not None:   # lo mismo, si quien tiene razón es el mercado
            q["hits_if_market_right"] = hits_summary(market[np.arange(14), P.argmax(axis=1)])
        second = np.sort(P, axis=1)[:, -2]
        q["most_open"] = [int(n) for n in np.asarray(fx.n)[np.argsort(-second)[:4]]]
    return out


def seal(boleto_path, ledger_dir: Path = LEDGER, now: datetime | None = None, n_sims: int = 20000) -> str:
    """Crea la ronda de La Quiniela y sella a todos los pronosticadores. Falla si ya ha empezado."""
    boleto = load_boleto(boleto_path)
    now = now or ledger.now_utc()
    df = data.load_matches(ALL_LEAGUES)
    fx, pleno = boleto_fixtures(df, boleto)
    round_id = boleto.get("id") or f"{boleto['fecha']}_quiniela_j{boleto['jornada']}"
    extra = {"kind": "quiniela", "jornada": boleto["jornada"], "fecha": boleto["fecha"],
             "cierre_utc": boleto.get("cierre_utc"), "bote": boleto.get("bote"), "fuentes": boleto.get("fuentes"),
             "pleno15": {"id": ledger.match_id(pleno.home, pleno.away), "home": pleno.home, "away": pleno.away,
                         "league": pleno.league, "kickoff_utc": pleno.kickoff_utc}}
    forecasts = forecast(df, fx, pleno, asof=pd.Timestamp(now.date()), boleto=boleto, n_sims=n_sims)
    ledger.create_round(round_id, "QUINIELA", f"La Quiniela · jornada {boleto['jornada']}", fx,
                        ledger=ledger_dir, extra=extra, now=now)
    for name, fc in forecasts.items():
        ledger.add_forecast(round_id, name, fc["probs"], kind=fc["kind"], note=fc["note"], extras=fc["extras"],
                            ledger=ledger_dir, now=now)
    return round_id


def add_cuant(round_id: str, n: int = 1000, ledger_dir: Path = LEDGER, now: datetime | None = None) -> dict:
    """Añade a una ronda sin empezar el pronosticador `cuant` y sus n columnas de cobertura, en orden."""
    from . import cuant
    info = ledger.load_round(round_id, ledger_dir)
    P = cuant.fixture_probs(info["matches"])
    block = {"column": column(P), "hits": hits_summary(P.max(axis=1))}
    ref = ((info["forecasts"].get("mercado") or {}).get("extras") or {}).get("quiniela", {}).get("pleno15")
    if ref:
        block["pleno15"] = ref
    cov = cuant.coverage(P, n)
    ledger.add_forecast(round_id, "cuant", {m["id"]: p.tolist() for m, p in zip(info["matches"], P)}, kind="modelo",
                        note="Cuotas media y mejor sin margen (potencia), recalibradas con 47.694 partidos",
                        extras={"quiniela": block, "cobertura": cov}, ledger=ledger_dir, now=now)
    return cov


# --------------------------------------------------------------------------- puntuar
def score_quiniela(info: dict, verdict: dict, results: dict) -> dict:
    """Aciertos de la columna de cada pronosticador y su pleno al 15 (lo llama `ledger.score_round`)."""
    outcome = {r["id"]: r["outcome"] for r in verdict["results"]}
    pl = info["pleno15"]
    res = results.get((pl["league"], pl["id"]))
    actual = None if res is None else (min(res[0], 3), min(res[1], 3))
    board = []
    for name, fc in info["forecasts"].items():
        col = column([fc["probs"][m["id"]] for m in info["matches"]])
        row = {"forecaster": name, "kind": fc["kind"], "column": col, "n": len(outcome),
               "hits": sum(outcome.get(m["id"]) == c for m, c in zip(info["matches"], col))}
        block = ((fc.get("extras") or {}).get("quiniela") or {}).get("pleno15")
        if block:
            row["pleno_pick"] = block["pick"]
            if actual is not None:
                row["pleno_hit"] = block["pick"] == f"{GOALS[actual[0]]}-{GOALS[actual[1]]}"
                row["pleno_log_loss"] = float(-np.log(max(block["grid"][actual[0]][actual[1]], 1e-4)))
        row["category"] = category(row["hits"], row.get("pleno_hit")) if verdict["complete"] else "en juego"
        board.append(row)
    board.sort(key=lambda r: (-r["hits"], r.get("pleno_log_loss", 99), r["forecaster"]))
    out = {"board": board, "signs": "".join(outcome.get(m["id"], "·") for m in info["matches"])}
    cov = ((info["forecasts"].get("cuant") or {}).get("extras") or {}).get("cobertura")
    if cov and verdict["complete"]:
        hits = [sum(a == b for a, b in zip(c, out["signs"])) for c in cov["columnas"]]
        out["cobertura"] = {"mejor": max(hits), "primera_con_12": next((k for k, h in enumerate(hits, 1) if h >= 12), None),
                            "con_aciertos": {str(h): hits.count(h) for h in range(10, 15)}}
    if res is not None:
        out["pleno_result"] = (f"{display(pl['home'])} {res[0]} – {res[1]} {display(pl['away'])} "
                               f"({GOALS[actual[0]]}-{GOALS[actual[1]]})")
        out["pleno_cell"] = [int(actual[0]), int(actual[1])]
    return out
