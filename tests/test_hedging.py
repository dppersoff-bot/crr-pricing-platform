from dataclasses import replace

import numpy as np
import pytest

from crr_platform import Contract, Market, cvar, hedge_pnl, simulate_paths
from crr_platform import deep_hedging as DH
from crr_platform import hedging as H
from crr_platform import optimize as O

C = Contract()


@pytest.mark.parametrize("model", ["gbm", "heston", "gjr"])
def test_paths_are_martingales_under_q(model):
    m = Market(model=model, N=12)
    S = simulate_paths(C, m, 40_000, seed=3)
    disc = np.exp(-(C.r - C.q) * C.T)
    assert (S[:, -1] * disc).mean() == pytest.approx(C.S0, rel=0.015)


def test_delta_hedge_is_nearly_perfect_in_crr_world():
    """GBM, pas de frais, réajustement fin : l'erreur de couverture tend vers 0."""
    m = Market(model="gbm", cost=0.0, N=252)
    S = simulate_paths(C, m, 4000, seed=1)
    pnl = hedge_pnl(S, H.crr_deltas(S, C, m), C, m)
    assert abs(pnl.mean()) < 0.05 and pnl.std() < 0.8


def test_band_zero_equals_delta_hedge():
    m = Market(N=26)
    S = simulate_paths(C, m, 500, seed=2)
    D = H.crr_deltas(S, C, m)
    assert np.allclose(H.band_strategy(S, C, m, C.sigma, 0.0), D)


def test_objective_and_optimizers_improve_on_baseline():
    m = Market(N=26)
    S = simulate_paths(C, m, 1500, seed=4)
    base = cvar(hedge_pnl(S, H.crr_deltas(S, C, m), C, m))
    for opt in (O.pso, O.bayes_opt):
        f = H.Objective(S, C, m)
        theta, val = opt(f, budget=24, seed=0)[:2]
        assert f.n_evals <= 24 and val < base
        assert np.all(theta >= f.lb - 1e-12) and np.all(theta <= f.ub + 1e-12)


@pytest.mark.parametrize("q", [0.0, 0.03])
def test_deep_hedging_gradient(q):
    c = replace(C, q=q); m = Market(N=12)
    S = simulate_paths(c, m, 300, seed=5)
    X, Dc = DH.features(S, c, m)
    net = DH.BandNet(seed=1); net.P["b3"][:] = [0.05, -1.0, -1.2]
    w = np.quantile(-DH.run(net, X, Dc, S, c, m, grad=False)[0], 0.9)
    _, g, _ = DH.run(net, X, Dc, S, c, m, w)
    for k, idx in (("W1", (2, 3)), ("W2", (4, 7)), ("W3", (3, 1)), ("b3", (0,)), ("b3", (2,))):
        old = net.P[k][idx]; eps = 1e-6
        net.P[k][idx] = old + eps; lp = DH.run(net, X, Dc, S, c, m, w)[0]
        net.P[k][idx] = old - eps; lm = DH.run(net, X, Dc, S, c, m, w)[0]
        net.P[k][idx] = old
        num = (lp - lm) / (2 * eps)
        assert g[k][idx] == pytest.approx(num, rel=1e-5, abs=1e-8), k


def test_deep_hedging_learns():
    m = Market(N=12)
    S = simulate_paths(C, m, 4000, seed=6)
    net, hist = DH.train(S, C, m, iters=150, batch=1000)
    assert np.mean(hist[-20:]) < np.mean(hist[:20])


def test_leland_sigma_above_sigma():
    assert H.leland_sigma(C, Market(cost=0.005)) > C.sigma
    assert H.leland_sigma(C, Market(cost=0.0)) == pytest.approx(C.sigma)
