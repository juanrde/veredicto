import shutil

import numpy as np
import pytest

from veredicto import cuant


def test_power_devig_sums_to_one_and_favours_the_favourite():
    odds = np.array([[1.20, 7.0, 15.0], [2.5, 3.3, 2.8]])
    p = cuant.devig_power(odds)
    prop = (1 / odds) / (1 / odds).sum(axis=1, keepdims=True)
    assert np.allclose(p.sum(axis=1), 1) and p[0, 0] > prop[0, 0]


def test_predict_is_a_distribution_in_the_right_order():
    p = cuant.predict([[1.5, 4.2, 6.5], [6.5, 4.2, 1.5]], [[1.55, 4.4, 7.0], [7.0, 4.4, 1.55]])
    assert np.allclose(p.sum(axis=1), 1) and p[0].argmax() == 0 and p[1].argmax() == 2


@pytest.mark.skipif(shutil.which("g++") is None, reason="sin compilador de C++")
def test_coverage_matches_simulation():
    rng = np.random.default_rng(0)
    P = rng.dirichlet([6, 3, 3], size=14)
    cov = cuant.coverage(P, 40)
    assert cov["p12"] == sorted(cov["p12"]) and len(set(cov["columnas"])) == 40
    C = np.array([["1X2".index(s) for s in c] for c in cov["columnas"]])
    sims = (rng.random((40000, 14, 1)) > P.cumsum(axis=1)[None]).sum(axis=2).clip(0, 2)
    real = ((sims[:, None, :] == C[None]).sum(axis=2).max(axis=1) >= 12).mean()
    assert abs(real - cov["p12"][-1]) < 0.01
