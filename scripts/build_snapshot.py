"""Construye los ficheros de `data/` a partir de las fuentes originales.

Se ejecutó una vez (18-dic-2026) para crear la foto de datos que viaja con el
repositorio. Se guarda aquí para que la procedencia de cada dato sea reproducible.

Uso:  python scripts/build_snapshot.py RUTA_Matches.csv RUTA_played.json RUTA_openfootball_es1.json
"""
import json
import sys

import pandas as pd

TOP5 = ["SP1", "E0", "D1", "I1", "F1"]
# nombres cortos usados al recopilar LaLiga 2026-27  ->  nombres de football-data.co.uk
TO_FD = {
    "Athletic": "Ath Bilbao", "Atlético": "Ath Madrid", "Alavés": "Alaves", "Málaga": "Malaga",
    "Deportivo": "La Coruna", "Espanyol": "Espanol", "Rayo": "Vallecano", "Racing": "Santander",
    "Real Sociedad": "Sociedad",
}
OPENFOOTBALL = {
    "Athletic Club": "Ath Bilbao", "CA Osasuna": "Osasuna", "Club Atlético de Madrid": "Ath Madrid",
    "Deportivo Alavés": "Alaves", "Elche CF": "Elche", "FC Barcelona": "Barcelona", "Getafe CF": "Getafe",
    "Levante UD": "Levante", "Málaga CF": "Malaga", "RC Celta de Vigo": "Celta",
    "RC Deportivo La Coruña": "La Coruna", "RCD Espanyol de Barcelona": "Espanol",
    "Rayo Vallecano de Madrid": "Vallecano", "Real Betis Balompié": "Betis", "Real Madrid CF": "Real Madrid",
    "Real Racing Club de Santander": "Santander", "Real Sociedad de Fútbol": "Sociedad",
    "Sevilla FC": "Sevilla", "Valencia CF": "Valencia", "Villarreal CF": "Villarreal",
}


def main(matches_csv: str, played_json: str, openfootball_json: str) -> None:
    raw = pd.read_csv(matches_csv, low_memory=False)
    hist = raw[raw.Division.isin(TOP5) & (raw.MatchDate >= "2010-07-01")]
    hist = hist.dropna(subset=["FTHome", "FTAway"])
    hist = hist.rename(columns={
        "Division": "league", "MatchDate": "date", "HomeTeam": "home", "AwayTeam": "away",
        "FTHome": "hg", "FTAway": "ag", "OddHome": "odds_h", "OddDraw": "odds_d", "OddAway": "odds_a",
    })[["league", "date", "home", "away", "hg", "ag", "odds_h", "odds_d", "odds_a"]]
    hist[["hg", "ag"]] = hist[["hg", "ag"]].astype(int)

    # LaLiga 2026-27: resultados recopilados de laliga.com y openfootball, verificados contra la tabla oficial
    played = json.load(open(played_json, encoding="utf-8"))["played"]
    la = pd.DataFrame(played)
    la["home"] = la.h.map(lambda t: TO_FD.get(t, t))
    la["away"] = la.a.map(lambda t: TO_FD.get(t, t))
    la = la.rename(columns={"hg": "hg", "ag": "ag"})
    la["league"] = "SP1"
    la["source"] = la["round"].map(
        lambda r: "openfootball" if r <= 5 or r == 7 else "laliga.com")
    la = la[["league", "date", "round", "home", "away", "hg", "ag", "source"]].sort_values(["date", "home"])

    # comprobación cruzada con las primeras jornadas que sí trae el histórico
    early = hist[(hist.league == "SP1") & (hist.date >= "2026-07-01")]
    merged = early.merge(la, on=["home", "away"], suffixes=("_hist", "_mine"))
    mism = merged[(merged.hg_hist != merged.hg_mine) | (merged.ag_hist != merged.ag_mine)]
    print(f"Cruce histórico vs recopilación propia: {len(merged)} partidos comunes, {len(mism)} discrepancias")
    if len(mism):
        print(mism)
    unknown = (set(la.home) | set(la.away)) - set(hist[hist.league == "SP1"].home)
    assert not unknown, unknown

    # el histórico deja de usarse para SP1 2026-27: manda la recopilación verificada
    hist = hist[~((hist.league == "SP1") & (hist.date >= "2026-07-01"))]
    hist.to_csv("data/historico_top5.csv.gz", index=False, compression="gzip")
    la.to_csv("data/laliga_2026-27_resultados.csv", index=False)

    # calendario pendiente
    of = json.load(open(openfootball_json, encoding="utf-8"))["matches"]
    done = set(zip(la.home, la.away))
    rows = []
    for m in of:
        h, a = OPENFOOTBALL[m["team1"]], OPENFOOTBALL[m["team2"]]
        if (h, a) not in done:
            rows.append({"league": "SP1", "round": int(m["round"].split()[-1]), "date": m["date"],
                         "kickoff_utc": "", "home": h, "away": a})
    cal = pd.DataFrame(rows).sort_values(["round", "date", "home"])
    # horarios de la jornada 17 (UTC), de SportRadar, consultados el 18-dic-2026
    j17 = {
        ("Sevilla", "Santander"): "2026-12-19T13:00:00Z", ("Valencia", "Espanol"): "2026-12-19T15:15:00Z",
        ("Osasuna", "Villarreal"): "2026-12-19T17:30:00Z", ("Barcelona", "Sociedad"): "2026-12-19T20:00:00Z",
        ("Vallecano", "Malaga"): "2026-12-20T13:00:00Z", ("Celta", "Ath Madrid"): "2026-12-20T15:15:00Z",
        ("Alaves", "Elche"): "2026-12-20T17:30:00Z", ("Getafe", "Levante"): "2026-12-20T17:30:00Z",
        ("La Coruna", "Real Madrid"): "2026-12-20T20:00:00Z", ("Ath Bilbao", "Betis"): "2026-12-21T20:00:00Z",
    }
    for (h, a), ko in j17.items():
        sel = (cal.home == h) & (cal.away == a)
        assert sel.sum() == 1 and int(cal.loc[sel, "round"].iloc[0]) == 17, (h, a)
        cal.loc[sel, "kickoff_utc"] = ko
        cal.loc[sel, "date"] = ko[:10]
    cal.to_csv("data/laliga_2026-27_calendario.csv", index=False)
    print(len(hist), "partidos históricos;", len(la), "de LaLiga 2026-27;", len(cal), "pendientes")
    print(hist.groupby("league").date.agg(["min", "max", "count"]))


if __name__ == "__main__":
    main(*sys.argv[1:4])
