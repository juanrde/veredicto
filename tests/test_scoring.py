import numpy as np
import pytest

from veredicto import scoring


def test_log_loss_reference_values():
    uniform = np.full((4, 3), 1 / 3)
    y = np.array([0, 1, 2, 0])
    assert scoring.log_loss_each(uniform, y).mean() == pytest.approx(np.log(3))
    perfect = np.eye(3)[y]
    assert scoring.log_loss_each(perfect, y).mean() == pytest.approx(0, abs=1e-9)


def test_brier_bounds():
    y = np.array([0])
    assert scoring.brier_each(np.array([[1.0, 0, 0]]), y)[0] == 0
    assert scoring.brier_each(np.array([[0, 0, 1.0]]), y)[0] == 2


def test_rps_knows_the_draw_is_in_the_middle():
    # gana el visitante: haber dicho "empate" es menos grave que haber dicho "local"
    y = np.array([2])
    said_home = scoring.rps_each(np.array([[1.0, 0, 0]]), y)[0]
    said_draw = scoring.rps_each(np.array([[0, 1.0, 0]]), y)[0]
    assert said_draw < said_home
    assert said_home == pytest.approx(1.0)


def test_devig_removes_the_margin():
    odds = np.array([[1.50, 4.20, 6.50]])
    p = scoring.devig(odds)
    assert (1 / odds).sum() > 1          # las cuotas llevan margen
    assert p.sum() == pytest.approx(1)   # las probabilidades ya no
    assert p[0, 0] > p[0, 1] > p[0, 2]


def test_calibration_of_a_calibrated_forecaster():
    rng = np.random.default_rng(0)
    P = rng.dirichlet([2, 1.2, 1.5], size=20000)
    y = np.array([rng.choice(3, p=p) for p in P])
    table = scoring.calibration_table(P, y)
    assert scoring.expected_calibration_error(table) < 0.01
    overconfident = scoring.normalize(P ** 3)
    assert scoring.expected_calibration_error(scoring.calibration_table(overconfident, y)) > 0.05


def test_paired_bootstrap_sign_and_interval():
    rng = np.random.default_rng(1)
    worse = rng.normal(1.0, 0.1, 500)
    better = worse - 0.05
    res = scoring.paired_bootstrap(better, worse)
    assert res["diff"] == pytest.approx(-0.05)
    assert res["hi"] < 0
