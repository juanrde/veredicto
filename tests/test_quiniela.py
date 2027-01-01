from datetime import datetime, timezone
from itertools import product

import numpy as np
import pandas as pd
import pytest

from veredicto import data, ledger, quiniela
from veredicto.config import ALL_LEAGUES, HYPER, LEAGUES
from veredicto.data import add_season
from veredicto.forecast import grid4
from veredicto.models.dixon_coles import DixonColes
from veredicto.models.features import build_features

T1 = datetime(2027, 1, 1, 10, 0, tzinfo=timezone.utc)
T2 = datetime(2027, 1, 1, 11, 0, tzinfo=timezone.utc)


def test_hits_distribution_matches_brute_force():
    p = [0.6, 0.5, 0.8, 0.35]
    brute = np.zeros(5)
    for hits in product([0, 1], repeat=4):
        brute[sum(hits)] += np.prod([q if h else 1 - q for q, h in zip(p, hits)])
    assert np.allclose(quiniela.hits_distribution(p), brute)
    s = quiniela.hits_summary([0.5] * 14)
    assert s["expected"] == 7.0 and abs(sum(s["dist"]) - 1) < 1e-4
    assert abs(s["p_all"] - 0.5 ** 14) < 1e-8


def test_grid4_groups_three_or_more_goals_as_M():
    M = np.full((11, 11), 1 / 121)
    G = grid4(M)
    assert G.shape == (4, 4) and abs(G.sum() - 1) < 1e-12
    assert abs(G[0, 0] - 1 / 121) < 1e-12 and abs(G[3, 3] - 64 / 121) < 1e-12 and abs(G[1, 3] - 8 / 121) < 1e-12


def test_pleno_pick_is_the_most_likely_cell():
    block = quiniela.pleno_block(quiniela.pleno_from_marginals([26, 56, 14, 4], [4, 10, 21, 65]), "prueba")
    assert block["pick"] == "1-M" and abs(block["p_pick"] - 0.56 * 0.65) < 1e-4
    assert quiniela.column([[0.2, 0.3, 0.5], [0.5, 0.3, 0.2], [0.3, 0.4, 0.3]]) == "21X"
    assert quiniela.category(14, True) == "Pleno al 15" and quiniela.category(14, False).startswith("1ª")
    assert quiniela.category(10, None).startswith("5ª") and quiniela.category(9, True) == "sin premio"


def _fx(rows):
    return pd.DataFrame(rows, columns=["league", "home", "away", "kickoff_utc"])


def test_chain_follows_creation_order_not_names(tmp_path):
    """Una ronda con un nombre "anterior" creada después no rompe la cadena de las ya selladas."""
    ledger.create_round("2027-01-02_sp1_j18", "SP1", "Liga", _fx([["SP1", "A", "B", "2027-01-02T13:00:00Z"]]),
                        ledger=tmp_path, now=T1)
    ledger.add_forecast("2027-01-02_sp1_j18", "m", {"A__B": [0.5, 0.3, 0.2]}, ledger=tmp_path, now=T1)
    ledger.create_round("2027-01-02_quiniela", "QUINIELA", "Quiniela", _fx([["SP1", "A", "B", "2027-01-02T13:00:00Z"]]),
                        ledger=tmp_path, now=T2)
    ledger.add_forecast("2027-01-02_quiniela", "m", {"A__B": [0.5, 0.3, 0.2]}, ledger=tmp_path, now=T2)
    report = ledger.verify(tmp_path)
    assert [r["round"] for r in report] == ["2027-01-02_sp1_j18", "2027-01-02_quiniela"]
    assert all(r["ok"] for r in report)


def _quiniela_round(tmp_path):
    fx = _fx([["SP1", "A", "B", "2027-01-02T13:00:00Z"], ["SP2", "C", "D", "2027-01-02T15:00:00Z"],
              ["SP2", "E", "F", "2027-01-03T15:00:00Z"]])
    fx["n"] = [1, 2, 3]
    extra = {"kind": "quiniela", "pleno15": {"id": "G__H", "home": "G", "away": "H", "league": "SP1",
                                            "kickoff_utc": "2027-01-02T20:00:00Z"}}
    ledger.create_round("q", "QUINIELA", "Quiniela", fx, ledger=tmp_path, extra=extra, now=T1)
    pleno = quiniela.pleno_block(quiniela.pleno_from_marginals([50, 30, 15, 5], [10, 20, 30, 40]), "prueba")
    ledger.add_forecast("q", "bueno", {"A__B": [0.6, 0.2, 0.2], "C__D": [0.2, 0.5, 0.3], "E__F": [0.2, 0.2, 0.6]},
                        extras={"quiniela": {"pleno15": pleno}}, ledger=tmp_path, now=T1)
    ledger.add_forecast("q", "malo", {"A__B": [0.2, 0.2, 0.6], "C__D": [0.6, 0.2, 0.2], "E__F": [0.6, 0.2, 0.2]},
                        ledger=tmp_path, now=T1)


def test_quiniela_round_is_scored_across_leagues(tmp_path):
    _quiniela_round(tmp_path)
    rows = [("SP1", "2027-01-02", "A", "B", 2, 0), ("SP2", "2027-01-02", "C", "D", 1, 1), ("SP2", "2027-01-03", "E", "F", 0, 3),
            ("SP1", "2027-01-02", "G", "H", 0, 4),
            ("SP1", "2027-01-02", "C", "D", 5, 0)]   # mismo cruce en otra liga: no debe confundirse
    df = pd.DataFrame(rows, columns=["league", "date", "home", "away", "hg", "ag"])
    df["date"] = pd.to_datetime(df.date)
    verdict = ledger.score_round("q", add_season(df), ledger=tmp_path)
    assert verdict["complete"] and [r["outcome"] for r in verdict["results"]] == ["1", "X", "2"]
    q = verdict["quiniela"]
    best = q["board"][0]
    assert best["forecaster"] == "bueno" and best["hits"] == 3 and best["column"] == "1X2"
    assert best["pleno_pick"] == "0-M" and best["pleno_hit"] is True and q["pleno_cell"] == [0, 3]
    assert q["board"][1]["hits"] == 0 and "pleno_pick" not in q["board"][1]
    assert q["signs"] == "1X2" and "0 – 4" in q["pleno_result"]
    # las rondas de quiniela llevan su propia clasificación y no entran en la general
    assert ledger.cumulative_leaderboard(tmp_path) == []
    assert [r["forecaster"] for r in ledger.cumulative_leaderboard(tmp_path, quiniela=True)] == ["bueno", "malo"]


def test_quiniela_round_closes_at_first_kickoff(tmp_path):
    _quiniela_round(tmp_path)
    late = datetime(2027, 1, 2, 13, 0, tzinfo=timezone.utc)
    with pytest.raises(PermissionError):
        ledger.add_forecast("q", "tarde", {"A__B": [0.6, 0.2, 0.2], "C__D": [0.2, 0.5, 0.3], "E__F": [0.2, 0.2, 0.6]},
                            ledger=tmp_path, now=late)


def _matches(rows):
    df = pd.DataFrame(rows, columns=["league", "date", "home", "away", "hg", "ag"])
    df["date"] = pd.to_datetime(df.date)
    return add_season(df).sort_values(["date", "league", "home"]).reset_index(drop=True)


def test_relegated_team_enters_the_second_tier_above_average():
    df = _matches([("SP1", "2025-09-01", "Bajado", "Otro", 0, 1), ("SP2", "2025-09-01", "Viejo", "Rival", 1, 1),
                   ("SP2", "2026-09-01", "Bajado", "Viejo", 1, 0), ("SP2", "2026-09-08", "Subido", "Viejo", 1, 0)])
    f = build_features(df, HYPER)
    first = f[(df.league == "SP2") & (df.home == "Bajado")].iloc[0]
    assert first.elo_home == 1500 + HYPER.elo_relegated_gap
    assert f[(df.home == "Subido")].iloc[0].elo_home == 1500 - HYPER.elo_promoted_gap
    assert data.relegated_teams(df, "SP2", 2026) == {"Bajado", "Otro"}
    assert data.relegated_teams(df, "SP1", 2026) == frozenset()


def test_dixon_coles_prior_for_relegated_teams():
    rows = [("SP2", f"2025-{m:02d}-01", a, b, 1, 1) for m in (9, 10, 11) for a, b in (("V1", "V2"), ("V2", "V1"))]
    rows += [("SP2", "2026-09-01", "Nuevo", "V1", 1, 1), ("SP2", "2026-09-08", "V2", "Nuevo", 1, 1)]
    df = _matches(rows)
    plain = DixonColes(HYPER).fit(df, asof="2026-10-01")
    boosted = DixonColes(HYPER).fit(df, asof="2026-10-01", relegated={"Nuevo"})
    assert boosted.strengths("Nuevo")[0] > plain.strengths("Nuevo")[0]
    assert boosted.strengths("Nuevo")[1] > plain.strengths("Nuevo")[1]


def test_second_tier_is_only_loaded_on_request():
    assert set(data.load_matches().league) <= set(LEAGUES)
    everything = data.load_matches(ALL_LEAGUES)
    sp2 = everything[(everything.league == "SP2") & (everything.season == 2026) & everything.hg.notna()]
    assert len(sp2) >= 209 and sp2.duplicated(["home", "away"]).sum() == 0


def test_sealed_quiniela_round_is_consistent():
    """La ronda real: 14 partidos numerados, pleno aparte y columnas coherentes con las probabilidades."""
    rounds = [ledger.load_round(p.name) for p in ledger.round_dirs()]
    qs = [r for r in rounds if ledger.is_quiniela(r)]
    assert qs, "no hay ninguna ronda de La Quiniela sellada"
    for r in qs:
        assert [m["n"] for m in r["matches"]] == list(range(1, 15)) and r["pleno15"]["id"] not in {m["id"] for m in r["matches"]}
        for fc in r["forecasts"].values():
            P = [fc["probs"][m["id"]] for m in r["matches"]]
            assert fc["extras"]["quiniela"]["column"] == quiniela.column(P)
            assert abs(sum(fc["extras"]["quiniela"]["hits"]["dist"]) - 1) < 1e-3
