from datetime import datetime, timezone

import pandas as pd
import pytest

from veredicto import ledger
from veredicto.data import add_season

BEFORE = datetime(2026, 12, 18, 16, 0, tzinfo=timezone.utc)
AFTER = datetime(2026, 12, 19, 13, 5, tzinfo=timezone.utc)


def fixtures():
    return pd.DataFrame({
        "home": ["Sevilla", "Barcelona"], "away": ["Santander", "Sociedad"],
        "kickoff_utc": ["2026-12-19T13:00:00Z", "2026-12-19T20:00:00Z"],
    })


def probs(a=(0.6, 0.2, 0.2), b=(0.85, 0.1, 0.05)):
    return {"Sevilla__Santander": list(a), "Barcelona__Sociedad": list(b)}


def results(*scores):
    rows = [("SP1", "2026-12-19", h, a, x, y) for (h, a), (x, y) in
            zip([("Sevilla", "Santander"), ("Barcelona", "Sociedad")], scores)]
    df = pd.DataFrame(rows, columns=["league", "date", "home", "away", "hg", "ag"])
    df["date"] = pd.to_datetime(df.date)
    return add_season(df)


def test_seal_and_verify(tmp_path):
    ledger.create_round("r1", "SP1", "Prueba", fixtures(), ledger=tmp_path)
    ledger.add_forecast("r1", "modelo", probs(), ledger=tmp_path, now=BEFORE)
    report = ledger.verify(tmp_path)
    assert [r["ok"] for r in report] == [True]


def test_tampering_is_detected(tmp_path):
    ledger.create_round("r1", "SP1", "Prueba", fixtures(), ledger=tmp_path)
    path = ledger.add_forecast("r1", "modelo", probs(), ledger=tmp_path, now=BEFORE)
    path.write_text(path.read_text().replace("0.85", "0.95"))  # "arreglar" el pronóstico a posteriori
    report = ledger.verify(tmp_path)
    assert report[0]["ok"] is False
    assert "ha cambiado" in report[0]["problems"][0]


def test_smuggled_forecast_is_detected(tmp_path):
    ledger.create_round("r1", "SP1", "Prueba", fixtures(), ledger=tmp_path)
    path = ledger.add_forecast("r1", "modelo", probs(), ledger=tmp_path, now=BEFORE)
    (path.parent / "colado.json").write_text(path.read_text())
    assert ledger.verify(tmp_path)[0]["ok"] is False


def test_no_forecasts_after_kickoff(tmp_path):
    ledger.create_round("r1", "SP1", "Prueba", fixtures(), ledger=tmp_path)
    with pytest.raises(PermissionError):
        ledger.add_forecast("r1", "tramposo", probs(), ledger=tmp_path, now=AFTER)


def test_a_sealed_forecast_cannot_be_rewritten(tmp_path):
    ledger.create_round("r1", "SP1", "Prueba", fixtures(), ledger=tmp_path)
    ledger.add_forecast("r1", "modelo", probs(), ledger=tmp_path, now=BEFORE)
    with pytest.raises(FileExistsError):
        ledger.add_forecast("r1", "modelo", probs(), ledger=tmp_path, now=BEFORE)
    with pytest.raises(FileExistsError):
        ledger.create_round("r1", "SP1", "Prueba", fixtures(), ledger=tmp_path)


@pytest.mark.parametrize("bad", [
    {"Sevilla__Santander": [0.6, 0.2, 0.2]},                                            # falta un partido
    {"Sevilla__Santander": [0.6, 0.2, 0.5], "Barcelona__Sociedad": [0.8, 0.1, 0.1]},    # no suma 1
    {"Sevilla__Santander": [0.8, 0.2, 0.0], "Barcelona__Sociedad": [0.8, 0.1, 0.1]},    # un 0 %
    {"Sevilla__Santander": [0.6, 0.4], "Barcelona__Sociedad": [0.8, 0.1, 0.1]},         # solo dos números
])
def test_invalid_probabilities_are_rejected(tmp_path, bad):
    ledger.create_round("r1", "SP1", "Prueba", fixtures(), ledger=tmp_path)
    with pytest.raises(ValueError):
        ledger.add_forecast("r1", "malo", bad, ledger=tmp_path, now=BEFORE)


def test_percentages_are_accepted_and_normalised(tmp_path):
    ledger.create_round("r1", "SP1", "Prueba", fixtures(), ledger=tmp_path)
    ledger.add_forecast("r1", "ref", probs(a=(62.4, 20, 17.6), b=(86, 8.4, 5.6)), ledger=tmp_path, now=BEFORE)
    p = ledger.load_round("r1", tmp_path)["forecasts"]["ref"]["probs"]["Sevilla__Santander"]
    assert p == pytest.approx([0.624, 0.2, 0.176])


def test_scoring_ranks_the_better_forecaster_first(tmp_path):
    ledger.create_round("r1", "SP1", "Prueba", fixtures(), ledger=tmp_path)
    bands = {k: {"p05": 1, "p95": 4} for k in ("total_goals", "home_wins", "draws", "away_wins", "over_2_5")}
    ledger.add_forecast("r1", "bueno", probs(), ledger=tmp_path, now=BEFORE, extras={"bands": bands})
    ledger.add_forecast("r1", "malo", probs(a=(0.1, 0.2, 0.7), b=(0.1, 0.2, 0.7)), ledger=tmp_path, now=BEFORE)
    assert ledger.score_round("r1", results()[0:0], ledger=tmp_path) is None  # sin resultados todavía
    verdict = ledger.score_round("r1", results((2, 1), (3, 0)), ledger=tmp_path)
    assert verdict["complete"] and [r["forecaster"] for r in verdict["leaderboard"]] == ["bueno", "malo"]
    assert verdict["leaderboard"][0]["hits"] == 2
    by_name = {r["quantity"]: r for r in verdict["bands"]["bueno"]}
    assert by_name["total_goals"]["actual"] == 6 and by_name["total_goals"]["inside"] is False
    assert by_name["home_wins"]["inside"] is True
    assert ledger.verify(tmp_path)[0]["ok"]  # puntuar no rompe el sello
    board = ledger.cumulative_leaderboard(tmp_path)
    assert board[0]["forecaster"] == "bueno" and board[0]["n"] == 2


def test_last_seasons_result_does_not_count(tmp_path):
    ledger.create_round("r1", "SP1", "Prueba", fixtures(), ledger=tmp_path)
    ledger.add_forecast("r1", "modelo", probs(), ledger=tmp_path, now=BEFORE)
    old = results((2, 1), (3, 0))
    old["date"] = pd.Timestamp("2025-12-20")
    assert ledger.score_round("r1", add_season(old.drop(columns="season")), ledger=tmp_path) is None


def test_rounds_are_chained(tmp_path):
    for rid in ("2026-12-19_a", "2026-12-26_b"):
        ledger.create_round(rid, "SP1", rid, fixtures(), ledger=tmp_path)
        ledger.add_forecast(rid, "modelo", probs(), ledger=tmp_path, now=BEFORE)
    first, second = ledger.verify(tmp_path)
    assert first["ok"] and second["ok"]
    seal2 = ledger.load_round("2026-12-26_b", tmp_path)["seal"]
    assert seal2["previous_chain_hash"] == first["chain_hash"]


def test_hash_survives_windows_line_endings(tmp_path):
    ledger.create_round("r1", "SP1", "Prueba", fixtures(), ledger=tmp_path)
    path = ledger.add_forecast("r1", "modelo", probs(), ledger=tmp_path, now=BEFORE)
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))  # lo que hace git en Windows
    assert ledger.verify(tmp_path)[0]["ok"]
