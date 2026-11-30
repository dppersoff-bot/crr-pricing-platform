from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from crr_platform import (METHODS, ArbitrageError, Contract, bs_greeks, bs_price, build_tree, convergence_table,
                          greeks, hedge_table, implied_vol, odd_even_average, price, richardson)

CASE = Contract()  # cas du rapport : S0 = 100, K = 95, T = 1, u = 1,25, d = 0,80, R = 1,02


def test_hand_calculation_two_periods():
    """Le moteur retrouve exactement l'arbre calculé à la main, y compris aux nœuds intermédiaires."""
    tr = build_tree(CASE, 2)
    assert tr["params"].u == pytest.approx(1.25, abs=1e-12)
    assert tr["params"].d == pytest.approx(0.80, abs=1e-12)
    assert tr["params"].p == pytest.approx(22 / 45, abs=1e-12)
    expected = {(0, 0): Fraction(3_470_500, 210_681), (1, 1): Fraction(1_625, 51), (1, 0): Fraction(1_100, 459),
                (2, 2): Fraction(245, 4), (2, 1): Fraction(5), (2, 0): Fraction(0)}
    for (i, j), v in expected.items():
        assert tr["V"][i, j] == pytest.approx(float(v), abs=1e-10)
    assert price(CASE, 2) == pytest.approx(float(expected[(0, 0)]), abs=1e-10)


@pytest.mark.parametrize("q", [0.0, 0.03])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_self_financing_replication(kind, q):
    c = replace(CASE, kind=kind, q=q)
    H = hedge_table(build_tree(c, 5))
    assert H["écart"].abs().max() < 1e-10


@pytest.mark.parametrize("method,tol", [("CRR", 3e-3), ("JR", 5e-3), ("Tian", 5e-3), ("LR", 1e-5)])
def test_convergence_to_black_scholes(method, tol):
    p_bs = bs_price(CASE.S0, CASE.K, CASE.T, CASE.r, CASE.sigma)
    assert price(CASE, 1001, method) == pytest.approx(p_bs, abs=tol)


def test_leisen_reimer_second_order():
    p_bs = bs_price(CASE.S0, CASE.K, CASE.T, CASE.r, CASE.sigma)
    e1 = abs(price(CASE, 51, "LR") - p_bs); e2 = abs(price(CASE, 201, "LR") - p_bs)
    assert e2 < e1 / 10          # erreur en 1/N² : ×4 sur N → ÷16 sur l'erreur
    assert abs(richardson(CASE, 101) - p_bs) < 1e-6


def test_odd_even_average_reduces_mean_error():
    p_bs = bs_price(CASE.S0, CASE.K, CASE.T, CASE.r, CASE.sigma)
    plain = np.mean([abs(price(CASE, n) - p_bs) for n in range(50, 151)])
    averaged = np.mean([abs(odd_even_average(CASE, n) - p_bs) for n in range(50, 151)])
    assert averaged < plain


def test_put_call_parity_with_dividends():
    c = replace(CASE, q=0.02)
    call, put = price(c, 501, "LR"), price(replace(c, kind="put"), 501, "LR")
    assert call - put == pytest.approx(c.S0 * np.exp(-c.q * c.T) - c.K * np.exp(-c.r * c.T), abs=1e-8)


def test_american_options():
    # Hull, Options, Futures and Other Derivatives : put américain S = K = 50, r = 10 %, σ = 40 %, T = 5 mois
    ap = Contract(S0=50, K=50, r=0.10, sigma=0.40, T=5 / 12, kind="put", style="american")
    assert price(ap, 5) == pytest.approx(4.49, abs=0.005)
    assert price(ap, 2000) == pytest.approx(4.284, abs=0.002)
    assert price(ap, 501) > price(replace(ap, style="european"), 501)
    # call américain sans dividende = call européen (pas d'exercice anticipé optimal)
    ac = replace(CASE, style="american")
    assert price(ac, 300) == pytest.approx(price(CASE, 300), abs=1e-10)


def test_greeks_match_black_scholes():
    g, ref = greeks(CASE, 501, "LR"), bs_greeks(CASE.S0, CASE.K, CASE.T, CASE.r, CASE.sigma)
    for k, tol in (("price", 1e-5), ("delta", 5e-4), ("gamma", 1e-4), ("theta", 1e-3), ("vega", 1e-4), ("rho", 1e-4)):
        assert g[k] == pytest.approx(ref[k], abs=tol), k


def test_implied_vol_roundtrip():
    target = price(replace(CASE, sigma=0.27), 301, "LR")
    assert implied_vol(target, CASE) == pytest.approx(0.27, abs=1e-6)


def test_arbitrage_guard():
    with pytest.raises(ArbitrageError):
        price(Contract(sigma=0.01, r=0.20), 2)


def test_convergence_table_shape():
    df = convergence_table(CASE, [2, 3, 10, 11, 100, 101])
    assert set(df["méthode"]) == set(METHODS)
    assert (df[df["méthode"] == "LR"]["N"] % 2 == 1).all()
    assert df.attrs["price_bs"] == pytest.approx(16.82687, abs=1e-4)
