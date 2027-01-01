"""Construye los datos de Segunda División (LaLiga Hypermotion) que usa La Quiniela.

Se ejecutó el 1-ene-2027. Dos ficheros:

    data/historico_sp2.csv.gz            Segunda desde 2010-11, con cuotas (dataset abierto de xgabora,
                                         que a su vez sale de football-data.co.uk)
    data/segunda_2026-27_resultados.csv  jornadas 1 a 19 de la 2026-27, copiadas de laliga.com
                                         (texto original en data/fuentes/segunda_2026-27_laliga.txt)

Comprobaciones que hace antes de escribir nada:
  - la clasificación calculada con los 209 partidos coincide con la oficial de laliga.com
    (puntos, ganados, empatados, perdidos, goles a favor y en contra de los 22 equipos);
  - las tres primeras jornadas coinciden con las que ya trae el histórico.

Uso:  python scripts/build_segunda.py RUTA_Matches.csv
"""
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# nombres de laliga.com -> nombres de football-data.co.uk
TO_FD = {
    "CD Castellón": "Castellon", "UD Almería": "Almeria", "Burgos CF": "Burgos", "SD Eibar": "Eibar",
    "RCD Mallorca": "Mallorca", "Granada CF": "Granada", "Girona FC": "Girona", "Córdoba CF": "Cordoba",
    "Real Valladolid CF": "Valladolid", "Real Sporting": "Sp Gijon", "UD Las Palmas": "Las Palmas",
    "Real Oviedo": "Oviedo", "CE Sabadell": "Sabadell", "CD Tenerife": "Tenerife", "CD Eldense": "Eldense",
    "FC Andorra": "Andorra", "CD Leganés": "Leganes", "Albacete BP": "Albacete", "R. Sociedad B": "Sociedad B",
    "Celta Fortuna": "Celta B", "Cádiz CF": "Cadiz", "AD Ceuta FC": "Ceuta",
}
# clasificación oficial tras la jornada 19 (laliga.com, 1-ene-2027): puntos, PJ, PG, PE, PP, GF, GC
OFFICIAL = {
    "Castellon": (46, 19, 14, 4, 1, 35, 6), "Almeria": (39, 19, 12, 3, 4, 34, 21), "Burgos": (33, 19, 10, 3, 6, 28, 25),
    "Eibar": (32, 19, 9, 5, 5, 28, 19), "Mallorca": (32, 19, 8, 8, 3, 21, 12), "Granada": (32, 19, 9, 5, 5, 25, 19),
    "Girona": (31, 19, 9, 4, 6, 31, 20), "Cordoba": (30, 19, 9, 3, 7, 38, 33), "Valladolid": (28, 19, 8, 4, 7, 31, 27),
    "Sp Gijon": (28, 19, 8, 4, 7, 19, 20), "Las Palmas": (27, 19, 8, 3, 8, 28, 30), "Oviedo": (26, 19, 7, 5, 7, 24, 25),
    "Sabadell": (25, 19, 5, 10, 4, 17, 17), "Tenerife": (24, 19, 5, 9, 5, 21, 24), "Eldense": (24, 19, 7, 3, 9, 23, 27),
    "Andorra": (23, 19, 7, 2, 10, 25, 32), "Leganes": (20, 19, 5, 5, 9, 20, 33), "Albacete": (19, 19, 5, 4, 10, 22, 29),
    "Sociedad B": (17, 19, 4, 5, 10, 23, 34), "Celta B": (16, 19, 3, 7, 9, 24, 34), "Cadiz": (15, 19, 3, 6, 10, 26, 29),
    "Ceuta": (7, 19, 1, 4, 14, 16, 43),
}


def main(matches_csv: str) -> None:
    raw = pd.read_csv(matches_csv, low_memory=False)
    hist = raw[(raw.Division == "SP2") & (raw.MatchDate >= "2010-07-01")].dropna(subset=["FTHome", "FTAway"])
    hist = hist.rename(columns={
        "Division": "league", "MatchDate": "date", "HomeTeam": "home", "AwayTeam": "away",
        "FTHome": "hg", "FTAway": "ag", "OddHome": "odds_h", "OddDraw": "odds_d", "OddAway": "odds_a",
    })[["league", "date", "home", "away", "hg", "ag", "odds_h", "odds_d", "odds_a"]]
    hist[["hg", "ag"]] = hist[["hg", "ag"]].astype(int)

    rows = []
    for line in (ROOT / "data/fuentes/segunda_2026-27_laliga.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        rnd, date, home, away, score = line.split("|")
        hg, ag = score.split("-")
        rows.append({"league": "SP2", "date": pd.to_datetime(date, format="%d.%m.%Y").strftime("%Y-%m-%d"),
                     "round": int(rnd), "home": TO_FD[home], "away": TO_FD[away], "hg": int(hg), "ag": int(ag),
                     "source": "laliga.com"})
    cur = pd.DataFrame(rows).sort_values(["date", "home"])

    table = defaultdict(lambda: [0] * 7)
    for r in cur.itertuples():
        for team, gf, gc in ((r.home, r.hg, r.ag), (r.away, r.ag, r.hg)):
            t = table[team]
            t[1] += 1; t[5] += gf; t[6] += gc
            t[0] += 3 if gf > gc else (1 if gf == gc else 0)
            t[2 + (0 if gf > gc else 1 if gf == gc else 2)] += 1
    wrong = {t: (tuple(v), OFFICIAL[t]) for t, v in table.items() if tuple(v) != OFFICIAL[t]}
    assert not wrong and len(table) == 22, wrong
    print(f"Segunda 2026-27: {len(cur)} partidos; la clasificación calculada coincide con la oficial en los 22 equipos")

    early = hist[hist.date >= "2026-07-01"].merge(cur, on=["home", "away"], suffixes=("_hist", "_mine"))
    mism = early[(early.hg_hist != early.hg_mine) | (early.ag_hist != early.ag_mine)]
    print(f"Cruce con el histórico: {len(early)} partidos comunes, {len(mism)} discrepancias")
    assert len(mism) == 0, mism
    unknown = (set(cur.home) | set(cur.away)) - set(hist.home)
    assert not unknown, unknown

    hist.to_csv(ROOT / "data/historico_sp2.csv.gz", index=False, compression="gzip")
    cur.to_csv(ROOT / "data/segunda_2026-27_resultados.csv", index=False)
    print(f"escrito data/historico_sp2.csv.gz ({len(hist)} partidos, {hist.date.min()} a {hist.date.max()})")
    print("escrito data/segunda_2026-27_resultados.csv")


if __name__ == "__main__":
    main(sys.argv[1])
