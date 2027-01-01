"""Carga de datos en un único formato canónico.

Columnas canónicas de un partido:
    league, date, home, away, hg, ag, odds_h, odds_d, odds_a
`hg`/`ag` son NaN si el partido aún no se ha jugado. Los nombres de equipo son
los de football-data.co.uk ("Ath Madrid", "Sociedad"...), la fuente más usada.

Fuentes, de menor a mayor prioridad cuando un partido aparece en varias:
    1. data/historico_top5.csv.gz        foto del dataset abierto de xgabora (resultados + cuotas)
    2. data/fd/*.csv                     descargas de football-data.co.uk (`veredicto update`)
    3. data/laliga_2026-27_resultados.csv  resultados recopilados y verificados a mano

La Segunda División (data/historico_sp2.csv.gz y data/segunda_2026-27_resultados.csv) solo se
carga si se pide con `load_matches(leagues=ALL_LEAGUES)`: la usa La Quiniela y nada más.
"""
from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ALL_LEAGUES, DATA, LEAGUES, UPPER

CANON = ["league", "date", "home", "away", "hg", "ag", "odds_h", "odds_d", "odds_a"]
FD_URL = "https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"
FD_FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"


# La temporada 2019-20 se paró por la pandemia y acabó entre julio y principios de agosto de 2020.
_COVID_START, _COVID_END = pd.Timestamp("2020-07-01"), pd.Timestamp("2020-08-10")


def season_of(date) -> int:
    """Año de inicio de la temporada: julio de 2026 a junio de 2027 -> 2026."""
    d = pd.Timestamp(date)
    if _COVID_START <= d <= _COVID_END:
        return 2019
    return d.year if d.month >= 7 else d.year - 1


def add_season(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    season = np.where(df.date.dt.month >= 7, df.date.dt.year, df.date.dt.year - 1)
    covid = (df.date >= _COVID_START) & (df.date <= _COVID_END)
    df["season"] = np.where(covid, 2019, season)
    return df


def _canon(df: pd.DataFrame) -> pd.DataFrame:
    for c in CANON:
        if c not in df.columns:
            df[c] = np.nan
    out = df[CANON + [c for c in ("round", "kickoff_utc", "source") if c in df.columns]].copy()
    out["date"] = pd.to_datetime(out["date"])
    for c in ("hg", "ag", "odds_h", "odds_d", "odds_a"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def parse_football_data(source, leagues=LEAGUES) -> pd.DataFrame:
    """Convierte un CSV de football-data.co.uk (temporada o fixtures.csv) al formato canónico.

    Cuotas: se usa la media del mercado (AvgH/AvgD/AvgA) y, si falta, Bet365.
    """
    if isinstance(source, (str, Path)) and Path(str(source)).exists():
        raw = Path(source).read_bytes()
    elif isinstance(source, bytes):
        raw = source
    else:
        raw = str(source).encode("utf-8")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    df = pd.read_csv(io.StringIO(text))
    df = df.dropna(subset=["HomeTeam", "AwayTeam"])
    df = df[df["Div"].isin(leagues)]
    out = pd.DataFrame({
        "league": df["Div"],
        "date": pd.to_datetime(df["Date"], dayfirst=True, format="mixed"),
        "home": df["HomeTeam"].str.strip(),
        "away": df["AwayTeam"].str.strip(),
        "hg": df["FTHG"] if "FTHG" in df else np.nan,
        "ag": df["FTAG"] if "FTAG" in df else np.nan,
    })
    for canon, cols in (("odds_h", ("AvgH", "B365H")), ("odds_d", ("AvgD", "B365D")), ("odds_a", ("AvgA", "B365A"))):
        out[canon] = np.nan
        for c in cols:
            if c in df:
                out[canon] = out[canon].fillna(pd.to_numeric(df[c], errors="coerce"))
    if "Time" in df:
        # football-data publica la hora en horario del Reino Unido
        local = pd.to_datetime(df["Date"].astype(str) + " " + df["Time"].astype(str), dayfirst=True,
                               format="mixed", errors="coerce")
        utc = local.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
        out["kickoff_utc"] = utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ").fillna("")
    return _canon(out)


def download_football_data(seasons: list[int], leagues=tuple(ALL_LEAGUES), timeout=30) -> list[Path]:
    """Descarga las temporadas pedidas y el fichero de próximos partidos a data/fd/."""
    out_dir = DATA / "fd"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    jobs = [(FD_URL.format(season=f"{s % 100:02d}{(s + 1) % 100:02d}", div=div), out_dir / f"{div}_{s}.csv")
            for s in seasons for div in leagues]
    jobs.append((FD_FIXTURES_URL, out_dir / "fixtures.csv"))
    for url, path in jobs:
        req = urllib.request.Request(url, headers={"User-Agent": "veredicto/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                path.write_bytes(resp.read())
            written.append(path)
        except OSError as err:  # una liga sin fichero todavía no debe parar el resto
            print(f"aviso: no se pudo descargar {url}: {err}")
    return written


def load_matches(leagues=LEAGUES) -> pd.DataFrame:
    """Todos los partidos conocidos (jugados o no), sin duplicados, ordenados por fecha.

    Por defecto, solo las cinco grandes ligas. Con `leagues=ALL_LEAGUES` se añade la Segunda.
    """
    leagues = set(leagues)
    frames = []  # en orden de prioridad creciente
    for path in sorted(DATA.glob("*_calendario.csv")):
        cal = pd.read_csv(path)
        cal["source"] = "calendario"
        frames.append(_canon(cal))
    for path in sorted(DATA.glob("historico_*.csv.gz")):
        snap = pd.read_csv(path)
        snap["source"] = "xgabora"
        frames.append(_canon(snap))
    fd_dir = DATA / "fd"
    if fd_dir.exists():
        for path in sorted(fd_dir.glob("*.csv")):
            fd = parse_football_data(path, leagues)
            fd["source"] = "football-data.co.uk"
            frames.append(fd)
    for path in sorted(DATA.glob("*_resultados.csv")):
        manual = pd.read_csv(path)
        if "source" not in manual:
            manual["source"] = "manual"
        frames.append(_canon(manual))
    df = pd.concat(frames, ignore_index=True)
    df = df[df.league.isin(leagues)]
    for c in ("round", "kickoff_utc"):
        if c not in df:
            df[c] = np.nan
    df["kickoff_utc"] = df["kickoff_utc"].replace("", np.nan)
    df = add_season(df)
    # Un mismo cruce local-visitante solo ocurre una vez por temporada. `last()` se queda,
    # columna a columna, con el último valor no vacío: manda la fuente de mayor prioridad,
    # pero no se pierden las cuotas o el horario que solo traiga otra.
    key = ["league", "season", "home", "away"]
    df = df.groupby(key, as_index=False, sort=False).last()
    return df.sort_values(["date", "league", "home"]).reset_index(drop=True)


def played(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.hg.notna()].copy()


def fixtures(df: pd.DataFrame, league: str, start, end) -> pd.DataFrame:
    """Partidos sin jugar de una liga entre dos fechas (ambas incluidas)."""
    sel = (df.league == league) & df.hg.isna() & (df.date >= pd.Timestamp(start)) & (df.date <= pd.Timestamp(end))
    return df[sel].sort_values(["date", "kickoff_utc", "home"]).copy()


def relegated_teams(df: pd.DataFrame, league: str, season: int) -> frozenset:
    """Equipos que la temporada anterior jugaron en la liga de arriba de `league` (vacío si no tiene)."""
    upper = UPPER.get(league)
    if upper is None:
        return frozenset()
    prev = df[(df.league == upper) & (df.season == season - 1)]
    return frozenset(prev.home) | frozenset(prev.away)


def outcome(hg, ag) -> np.ndarray:
    """0 = gana local, 1 = empate, 2 = gana visitante."""
    hg, ag = np.asarray(hg), np.asarray(ag)
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
