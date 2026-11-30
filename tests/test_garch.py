import io

import pytest

from crr_platform import garch as G


def test_gjr_recovers_asymmetry_and_is_selected():
    prices = G.simulate_prices(n=4000, seed=7)
    res = G.compare(prices)
    assert res["best_name"] == "GJR-GARCH" and res["p_value"] < 0.01
    gj = res["gjr"]
    assert gj["gamma"] == pytest.approx(0.15, abs=0.06)
    assert gj["beta"] == pytest.approx(0.88, abs=0.05)
    assert gj["persistance"] < 1


def test_forecast_reverts_to_long_run():
    res = G.compare(G.simulate_prices(seed=3))
    path, sig = G.forecast(res["best"], res["r_pct"], 1.0)
    assert len(path) == 252 and 0.05 < sig < 0.6
    long_run = res["best"]["omega"] / (1 - res["best"]["persistance"])
    assert abs(path[-1] - long_run) < abs(path[0] - long_run)


def test_csv_reader_handles_iso_and_french_formats():
    s = G.simulate_prices(n=400)
    iso = s.reset_index().rename(columns={"index": "Date", "close": "Close"}).to_csv(index=False)
    fr = "\n".join(["date;cours"] + [f"{d:%d/%m/%Y};{v:.4f}".replace(".", ",") for d, v in s.items()])
    for text in (iso, fr):
        out = G.read_prices_csv(io.StringIO(text))
        assert len(out) == len(s) and out.index.is_monotonic_increasing
        assert out.index[0] == s.index[0]
