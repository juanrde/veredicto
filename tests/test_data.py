import numpy as np
import pandas as pd

from veredicto import data

FD_SAMPLE = (
    "\ufeffDiv,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,B365H,B365D,B365A,AvgH,AvgD,AvgA\n"
    "SP1,19/12/2026,13:00,Sevilla,Santander,2,1,H,1.60,4.10,5.50,1.62,4.05,5.40\n"
    "SP1,20/12/2026,20:00,La Coruna,Real Madrid,,,,8.00,5.25,1.36,,,\n"
    "XX9,20/12/2026,20:00,Otra,Liga,1,1,D,2,3,4,2,3,4\n"
)


def test_parse_football_data_format():
    df = data.parse_football_data(FD_SAMPLE)
    assert list(df.league) == ["SP1", "SP1"]            # descarta ligas que no seguimos
    assert df.date.iloc[0] == pd.Timestamp("2026-12-19")  # día/mes/año
    assert (df.hg.iloc[0], df.ag.iloc[0]) == (2, 1)
    assert np.isnan(df.hg.iloc[1])                       # partido sin jugar
    assert df.odds_h.iloc[0] == 1.62                     # media del mercado
    assert df.odds_h.iloc[1] == 8.00                     # si falta, Bet365
    assert df.kickoff_utc.iloc[0] == "2026-12-19T13:00:00Z"  # en diciembre, hora del Reino Unido = UTC


def test_season_assignment_including_the_2020_restart():
    assert data.season_of("2026-12-19") == 2026
    assert data.season_of("2027-05-30") == 2026
    assert data.season_of("2020-07-19") == 2019   # final de la 2019-20, aplazado por la pandemia
    assert data.season_of("2020-09-12") == 2020


def test_snapshot_is_consistent():
    df = data.load_matches()
    assert not df.duplicated(["league", "season", "home", "away"]).any()
    assert set(df.league) == {"SP1", "E0", "D1", "I1", "F1"}
    full = df[df.hg.notna()].groupby(["league", "season"]).size()
    assert full.loc[("SP1", 2025)] == 380 and full.loc[("D1", 2025)] == 306
    odds = df[(df.season >= 2015) & (df.season <= 2025) & df.hg.notna()][["odds_h", "odds_d", "odds_a"]]
    assert odds.notna().all(axis=1).mean() > 0.999


def test_laliga_2026_27_matches_the_official_table():
    """Clasificación oficial de laliga.com a 18-dic-2026 (tras la jornada 16)."""
    df = data.load_matches()
    cur = df[(df.league == "SP1") & (df.season == 2026)]
    played = cur[cur.hg.notna() & (cur.date <= "2026-12-18")]
    assert len(played) == 162 and len(cur) == 380
    pts = {}
    for h, a, x, y in zip(played.home, played.away, played.hg, played.ag):
        pts[h] = pts.get(h, 0) + (3 if x > y else 1 if x == y else 0)
        pts[a] = pts.get(a, 0) + (3 if y > x else 1 if x == y else 0)
    official = {"Barcelona": 48, "Real Madrid": 40, "Ath Madrid": 35, "Betis": 31, "Sevilla": 26, "Sociedad": 25,
                "Ath Bilbao": 24, "Villarreal": 24, "Alaves": 21, "Santander": 21, "La Coruna": 19, "Osasuna": 19,
                "Espanol": 18, "Vallecano": 18, "Valencia": 17, "Celta": 14, "Levante": 13, "Getafe": 13,
                "Elche": 12, "Malaga": 5}
    assert pts == official
