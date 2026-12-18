import numpy as np
import pandas as pd
import pytest

from veredicto.config import HYPER
from veredicto.data import add_season
from veredicto.models.dixon_coles import DixonColes
from veredicto.models.features import build_features, mov_multiplier
from veredicto.models.logit import LogitForecaster


def synthetic_league(n_teams=10, rounds=6, seed=0):
    """Liga inventada con fuerzas conocidas, para comprobar que el modelo las recupera."""
    rng = np.random.default_rng(seed)
    teams = [f"T{i:02d}" for i in range(n_teams)]
    att = np.linspace(0.5, -0.5, n_teams)
    dfn = np.linspace(0.4, -0.4, n_teams)
    rows, day = [], pd.Timestamp("2024-08-01")
    for _ in range(rounds):
        for i in range(n_teams):
            for j in range(n_teams):
                if i != j:
                    lh = np.exp(0.1 + 0.25 + att[i] - dfn[j])
                    la = np.exp(0.1 + att[j] - dfn[i])
                    rows.append(("L", day, teams[i], teams[j], rng.poisson(lh), rng.poisson(la)))
                    day += pd.Timedelta(hours=8)
    df = pd.DataFrame(rows, columns=["league", "date", "home", "away", "hg", "ag"])
    return add_season(df), teams, att, dfn


def test_dixon_coles_recovers_known_strengths():
    df, teams, att, dfn = synthetic_league()
    model = DixonColes(HYPER).fit(df, asof=df.date.max() + pd.Timedelta(days=1))
    est_att = np.array([model.strengths(t)[0] for t in teams])
    est_dfn = np.array([model.strengths(t)[1] for t in teams])
    assert np.corrcoef(att, est_att)[0, 1] > 0.95
    assert np.corrcoef(dfn, est_dfn)[0, 1] > 0.95
    assert np.exp(model.home) > 1.1  # detecta la ventaja de campo


def test_dixon_coles_probabilities_are_valid_and_sensible():
    df, teams, *_ = synthetic_league()
    model = DixonColes(HYPER).fit(df, asof=df.date.max() + pd.Timedelta(days=1), with_cov=True)
    M = model.score_matrix(teams[0], teams[-1])
    assert M.sum() == pytest.approx(1) and (M >= 0).all()
    best_at_home = model.predict(teams[0], teams[-1])
    worst_at_home = model.predict(teams[-1], teams[0])
    assert best_at_home.sum() == pytest.approx(1)
    assert best_at_home[0] > 0.6 > worst_at_home[0]
    assert model.cov.shape == (2 + 2 * len(teams),) * 2
    assert (np.linalg.eigvalsh(model.cov) > 0).all()


def test_unknown_team_is_treated_as_promoted():
    df, teams, *_ = synthetic_league()
    model = DixonColes(HYPER).fit(df, asof=df.date.max() + pd.Timedelta(days=1))
    assert model.strengths("Recién Ascendido") == (-HYPER.dc_promoted, -HYPER.dc_promoted)
    assert model.predict(teams[0], "Recién Ascendido")[0] > 0.6


def test_features_do_not_leak_the_future():
    df, *_ = synthetic_league(rounds=2)
    before = build_features(df, HYPER)
    k = len(df) // 2
    changed = df.copy()
    changed.loc[changed.index[k], ["hg", "ag"]] = [9, 0]  # cambiamos el resultado del partido k
    after = build_features(changed, HYPER)
    # lo que se sabía antes del partido k (y en el propio k) no puede cambiar
    pd.testing.assert_frame_equal(before.iloc[: k + 1], after.iloc[: k + 1])
    assert not before.iloc[k + 1:].equals(after.iloc[k + 1:])


def test_unplayed_fixtures_get_features_but_do_not_update_ratings():
    df, teams, *_ = synthetic_league(rounds=2)
    fixture = pd.DataFrame([{"league": "L", "date": df.date.max() + pd.Timedelta(days=2), "home": teams[0],
                             "away": teams[1], "hg": np.nan, "ag": np.nan}])
    both = add_season(pd.concat([df, fixture, fixture], ignore_index=True))
    feats = build_features(both, HYPER)
    assert feats.iloc[-1].equals(feats.iloc[-2])
    assert np.isfinite(feats.iloc[-1].values).all()


def test_mov_multiplier_grows_with_goal_difference():
    values = [mov_multiplier(g) for g in range(0, 6)]
    assert values == sorted(values) and values[0] == values[1] == 1.0
    assert mov_multiplier(-3) == mov_multiplier(3)


def test_logit_forecaster_favours_the_higher_elo():
    rng = np.random.default_rng(0)
    diff = rng.normal(0, 150, 4000)
    p_home = 1 / (1 + 10 ** (-(diff + 60) / 400))
    u = rng.random(4000)
    y = np.where(u < p_home * 0.78, 0, np.where(u < p_home * 0.78 + 0.25, 1, 2))
    X = pd.DataFrame({"elo_diff": diff})
    model = LogitForecaster("elo").fit(X, y)
    P = model.predict(pd.DataFrame({"elo_diff": [-300.0, 0.0, 300.0]}))
    assert np.allclose(P.sum(axis=1), 1)
    assert P[0, 0] < P[1, 0] < P[2, 0]
