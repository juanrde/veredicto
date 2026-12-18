from veredicto import backtest, data


def test_walk_forward_ordering_on_one_season():
    """En 2018-19 (2 ligas): mercado < media de modelos < frecuencias históricas."""
    df = data.played(data.load_matches())
    df = df[df.league.isin(["SP1", "E0"]) & (df.season <= 2018)]
    preds, _ = backtest.predict_all(df, [2018])
    res = backtest.evaluate(preds)
    assert res["n_matches"] == 760
    ll = {m: v["log_loss"] for m, v in res["overall"].items()}
    assert ll["mercado"] < ll["media"] < ll["base"]
    assert ll["media"] <= max(ll["elo"], ll["forma"], ll["dixon_coles"])
    for m in backtest.MODELS:  # todas las probabilidades suman 1
        cols = [f"{m}_{k}" for k in "hda"]
        assert abs(preds[cols].sum(axis=1) - 1).max() < 1e-6
