"""Rutas, ligas e hiperparámetros del proyecto.

Los hiperparámetros se eligieron con `veredicto tune` sobre las temporadas de
validación (2015-16 a 2018-19) y quedaron congelados ANTES de mirar el periodo de
prueba (2019-20 a 2025-26). Ver `reports/tuning.json`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(os.environ.get("VEREDICTO_HOME", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
LEDGER = ROOT / "ledger"
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"

LEAGUES = {
    "SP1": "LaLiga",
    "E0": "Premier League",
    "D1": "Bundesliga",
    "I1": "Serie A",
    "F1": "Ligue 1",
}
# Segundas divisiones. Solo se usan para La Quiniela: no entran en el backtest principal
# ni en el entrenamiento de los modelos de las ligas de arriba.
SECOND_TIERS = {"SP2": "LaLiga Hypermotion"}
UPPER = {"SP2": "SP1"}   # la liga de la que llegan los descendidos
ALL_LEAGUES = {**LEAGUES, **SECOND_TIERS}

# Periodos (por año de inicio de temporada). La temporada 2019 es la 2019-20.
VALIDATION_SEASONS = (2015, 2016, 2017, 2018)
TEST_SEASONS = (2019, 2020, 2021, 2022, 2023, 2024, 2025)
TRAIN_LOOKBACK_SEASONS = 8  # temporadas previas con las que se entrenan los modelos logísticos

OUTCOMES = ("1", "X", "2")  # gana local, empate, gana visitante


@dataclass(frozen=True)
class Hyper:
    # Elo
    elo_k: float = 15.0          # cuánto se mueve el rating tras cada partido
    elo_home: float = 40.0       # ventaja de campo en puntos Elo
    elo_promoted_gap: float = 100.0  # un recién ascendido entra con 1500 - gap
    elo_relegated_gap: float = 50.0   # en una segunda división, un recién descendido entra con 1500 + gap
    # Dixon-Coles
    dc_xi: float = 0.002         # olvido por día: un partido de hace 1 año pesa exp(-0.002*365) = 0,48
    dc_ridge: float = 2.0        # penalización que encoge ataque/defensa hacia su valor a priori
    dc_promoted: float = 0.2     # los recién ascendidos parten con ataque y defensa -0,2 (en log)
    dc_relegated: float = 0.2    # en una segunda división, los recién descendidos parten con +0,2
    dc_window_days: int = 1280   # ~3,5 años de historia por ajuste
    # Forma (logit)
    form_short: int = 5          # partidos para los puntos recientes
    form_long: int = 10          # partidos para goles a favor / en contra


HYPER = Hyper()

# La Segunda es mucho más igualada que las grandes ligas: al modelo de goles le conviene encoger
# más las fuerzas de cada equipo hacia la media. Valores elegidos con `veredicto tune --league SP2`
# sobre las temporadas de validación de Segunda (reports/tuning_sp2.json); el resto no cambia.
HYPER_BY_LEAGUE = {"SP2": replace(HYPER, dc_ridge=8.0, dc_promoted=0.1, dc_relegated=0.2, elo_relegated_gap=50.0)}


def hyper_for(league: str) -> Hyper:
    return HYPER_BY_LEAGUE.get(league, HYPER)

# Nombres para mostrar (los datos usan los nombres de football-data.co.uk)
DISPLAY = {
    "Ath Bilbao": "Athletic", "Ath Madrid": "Atlético", "Alaves": "Alavés", "Malaga": "Málaga",
    "La Coruna": "Deportivo", "Espanol": "Espanyol", "Vallecano": "Rayo", "Santander": "Racing",
    "Sociedad": "Real Sociedad", "Sp Gijon": "Sporting", "Cadiz": "Cádiz", "Almeria": "Almería",
    "Leganes": "Leganés", "Cordoba": "Córdoba", "Castellon": "Castellón", "Oviedo": "Real Oviedo",
    "Sociedad B": "Real Sociedad B", "Celta B": "Celta Fortuna",
}


def display(team: str) -> str:
    return DISPLAY.get(team, team)
