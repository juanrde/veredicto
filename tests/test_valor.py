import numpy as np

from veredicto import valor


def test_outcomes_shells_and_sharing():
    rng = np.random.default_rng(1)
    P = rng.dirichlet([3, 2, 2], 14)
    w = valor.outcomes(P)
    c = int(w.argmax())
    assert abs(w.sum() - 1) < 1e-9 and valor.signs(c) == "".join("1X2"[i] for i in P.argmax(1))
    dist = np.array([1.0])
    for p in P.max(1):
        dist = np.append(dist * (1 - p), 0) + np.append(0, dist * p)
    assert np.allclose([g[c] for g in valor.shells(w)], dist[::-1][:5])   # 14, 13, 12, 11 y 10 aciertos
    k = rng.poisson(3.0, 200000)
    assert abs(valor.shared(100, 3.0) - (100 / (1 + k)).mean()) < 0.3
    assert round(float(valor.after_tax(79575.48)), 2) == 71660.38          # premio neto real de la jornada 32
