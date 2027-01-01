"""Variables previas a cada partido: Elo y forma reciente.

Se calculan en una sola pasada cronológica. Para cada partido se guarda lo que
se sabía ANTES de jugarlo y solo después se actualiza con su resultado, así
que no hay fuga de información del futuro (el error típico de estos proyectos).
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from ..config import HYPER, UPPER, Hyper

FEATURES = ["elo_diff", "ppg_diff", "gf_home", "ga_home", "gf_away", "ga_away"]
FEATURE_LABELS = {
    "elo_diff": "Diferencia de Elo",
    "ppg_diff": "Puntos por partido (últ. 5), diferencia",
    "gf_home": "Goles a favor del local (últ. 10)",
    "ga_home": "Goles en contra del local (últ. 10)",
    "gf_away": "Goles a favor del visitante (últ. 10)",
    "ga_away": "Goles en contra del visitante (últ. 10)",
}
LEAGUE_AVG_GOALS = 1.35   # valor neutro cuando un equipo aún no tiene partidos
LEAGUE_AVG_PPG = 1.37


def mov_multiplier(goal_diff: int) -> float:
    """Una goleada mueve más el Elo que un 1-0 (regla del World Football Elo)."""
    g = abs(goal_diff)
    if g <= 1:
        return 1.0
    if g == 2:
        return 1.5
    return (11.0 + g) / 8.0


def expected_score(r_home: float, r_away: float, home_adv: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-(r_home + home_adv - r_away) / 400.0))


def build_features(df: pd.DataFrame, hyper: Hyper = HYPER) -> pd.DataFrame:
    """Devuelve un DataFrame (mismo índice que `df`) con FEATURES y los Elo previos.

    `df` debe venir ordenado por fecha. Los partidos sin resultado (hg NaN)
    reciben sus variables pero no actualizan nada.

    Si `df` trae una segunda división junto a su primera (ver `config.UPPER`), un equipo que
    jugó arriba la temporada anterior entra en la segunda como recién descendido: 1500 + gap.
    """
    ratings: dict[str, dict[str, float]] = defaultdict(dict)
    first_season: dict[str, int] = {}
    last_seen: dict[str, tuple[str, int]] = {}   # equipo -> (liga, temporada) de su último partido
    pts = defaultdict(lambda: deque(maxlen=hyper.form_short))
    gf = defaultdict(lambda: deque(maxlen=hyper.form_long))
    ga = defaultdict(lambda: deque(maxlen=hyper.form_long))
    out = np.empty((len(df), len(FEATURES) + 2))

    def mean(dq, default):
        return sum(dq) / len(dq) if dq else default

    rows = zip(df.league.values, df.season.values, df.home.values, df.away.values, df.hg.values, df.ag.values)
    for i, (lg, season, h, a, hg, ag) in enumerate(rows):
        table = ratings[lg]
        first_season.setdefault(lg, season)
        upper = UPPER.get(lg)
        for t in (h, a):
            if upper is not None and last_seen.get(t) == (upper, season - 1):
                table[t] = 1500.0 + hyper.elo_relegated_gap   # acaba de bajar de la liga de arriba
            elif t not in table:
                # en la primera temporada con datos todos parten de 1500; después, un equipo nuevo es un ascendido
                table[t] = 1500.0 if season == first_season[lg] else 1500.0 - hyper.elo_promoted_gap
            last_seen[t] = (lg, season)
        rh, ra = table[h], table[a]
        kh, ka = (lg, h), (lg, a)
        out[i] = (
            rh - ra,
            mean(pts[kh], LEAGUE_AVG_PPG) - mean(pts[ka], LEAGUE_AVG_PPG),
            mean(gf[kh], LEAGUE_AVG_GOALS), mean(ga[kh], LEAGUE_AVG_GOALS),
            mean(gf[ka], LEAGUE_AVG_GOALS), mean(ga[ka], LEAGUE_AVG_GOALS),
            rh, ra,
        )
        if hg != hg:  # NaN: partido sin jugar
            continue
        score = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        delta = hyper.elo_k * mov_multiplier(int(hg - ag)) * (score - expected_score(rh, ra, hyper.elo_home))
        table[h] = rh + delta
        table[a] = ra - delta
        pts[kh].append(3 if hg > ag else (1 if hg == ag else 0))
        pts[ka].append(3 if ag > hg else (1 if hg == ag else 0))
        gf[kh].append(hg); ga[kh].append(ag)
        gf[ka].append(ag); ga[ka].append(hg)
    return pd.DataFrame(out, index=df.index, columns=FEATURES + ["elo_home", "elo_away"])
