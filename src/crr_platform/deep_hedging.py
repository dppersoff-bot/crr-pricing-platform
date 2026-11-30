"""Deep hedging (Buehler, Gonon, Teichmann & Wood, 2019) avec un réseau à bande de non-transaction
(Imaki et al., 2021), écrit en numpy avec rétropropagation manuelle à travers le temps.

Chaque date, un perceptron (4 → 32 → 32 → 3, tanh) lit l'état du marché et place une bande
[L_t, U_t] autour du delta CRR ; la position est ramenée dans la bande. Le réseau minimise
directement la CVaR du P&L, frais compris, via l'écriture de Rockafellar-Uryasev.
"""
from __future__ import annotations

from math import exp

import numpy as np

from .hedging import crr_deltas
from .lattice import Contract
from .market import Market, cvar, discount_factors, hedge_pnl

_softplus = lambda x: np.logaddexp(0, x)
_sigmoid = lambda x: 1 / (1 + np.exp(-x))


def features(S: np.ndarray, c: Contract, m: Market, lam: float = 0.8):
    """État observé : temps écoulé, moneyness, delta CRR, volatilité réalisée récente (EWMA)."""
    M = S.shape[0]; dt = c.T / m.N; lr = np.diff(np.log(S), axis=1)
    v = np.empty((M, m.N)); v[:, 0] = c.sigma ** 2
    for t in range(1, m.N):
        v[:, t] = lam * v[:, t - 1] + (1 - lam) * lr[:, t - 1] ** 2 / dt
    Dc = crr_deltas(S, c, m)
    X = np.stack([np.broadcast_to(np.arange(m.N) / m.N, (M, m.N)), np.log(S[:, :m.N] / c.K) / 0.3,
                  Dc, np.sqrt(v) / c.sigma - 1], -1)
    return X, Dc


class BandNet:
    def __init__(self, n_in: int = 4, n_hidden: int = 32, seed: int = 0):
        g = np.random.default_rng(seed)
        self.P = {"W1": g.normal(0, 1 / np.sqrt(n_in), (n_in, n_hidden)), "b1": np.zeros(n_hidden),
                  "W2": g.normal(0, 1 / np.sqrt(n_hidden), (n_hidden, n_hidden)), "b2": np.zeros(n_hidden),
                  "W3": g.normal(0, 0.01, (n_hidden, 3)), "b3": np.array([0.0, -3.0, -3.0])}

    def forward(self, X):
        P = self.P
        a1 = np.tanh(X @ P["W1"] + P["b1"]); a2 = np.tanh(a1 @ P["W2"] + P["b2"])
        return a2 @ P["W3"] + P["b3"], (X, a1, a2)

    def backward(self, gO, cache):
        X, a1, a2 = cache; P = self.P
        g = {"W3": a2.T @ gO, "b3": gO.sum(0)}
        d2 = (gO @ P["W3"].T) * (1 - a2 ** 2); g["W2"], g["b2"] = a1.T @ d2, d2.sum(0)
        d1 = (d2 @ P["W2"].T) * (1 - a1 ** 2); g["W1"], g["b1"] = X.T @ d1, d1.sum(0)
        return g

    def bands(self, X, Dc):
        O, _ = self.forward(X.reshape(-1, X.shape[-1])); O = O.reshape(*Dc.shape, 3)
        return Dc + O[..., 0] - _softplus(O[..., 1]), Dc + O[..., 0] + _softplus(O[..., 2])

    def save(self, path):
        np.savez(path, **self.P)

    @classmethod
    def load(cls, path):
        net = cls(); data = np.load(path)
        net.P = {k: data[k] for k in data.files}
        return net


def run(net: BandNet, X, Dc, S, c: Contract, m: Market, w: float | None = None, alpha: float = 0.95,
        grad: bool = True):
    """Propagation avant (positions, P&L) et, si grad, gradient exact de la perte CVaR."""
    M, N = S.shape[0], m.N; g = exp(c.q * c.T / N)
    O, cache = net.forward(X.reshape(-1, X.shape[-1])); O = O.reshape(M, N, 3)
    L = Dc + O[..., 0] - _softplus(O[..., 1]); U = Dc + O[..., 0] + _softplus(O[..., 2])
    D = np.empty((M, N)); lo = np.zeros((M, N), bool); up = np.zeros((M, N), bool)
    prev = np.zeros(M)
    for t in range(N):
        pre = prev * (g if t else 1.0)
        lo[:, t], up[:, t] = pre < L[:, t], pre > U[:, t]
        prev = np.clip(pre, L[:, t], U[:, t]); D[:, t] = prev
    pnl = hedge_pnl(S, D, c, m)
    if not grad:
        return pnl, D
    St = S * discount_factors(c, m)
    Df = np.concatenate([np.zeros((M, 1)), D, np.zeros((M, 1))], 1)
    trade = np.diff(Df, axis=1); trade[:, 1:] = Df[:, 2:] - g * Df[:, 1:-1]
    sgn = np.sign(trade)
    g_dir = (g * St[:, 1:] - St[:, :-1]) - m.cost * St[:, :N] * sgn[:, :N] + m.cost * g * St[:, 1:] * sgn[:, 1:]
    tail = (-pnl > w).astype(float)
    dL_dP = -tail / ((1 - alpha) * M); g_w = 1 - tail.sum() / ((1 - alpha) * M)
    G = np.zeros(M); gL = np.zeros((M, N)); gU = np.zeros((M, N))
    for t in range(N - 1, -1, -1):
        passe = (~lo[:, t + 1] & ~up[:, t + 1]) if t + 1 < N else np.zeros(M, bool)
        G = dL_dP * g_dir[:, t] + G * passe * g
        gL[:, t], gU[:, t] = G * lo[:, t], G * up[:, t]
    gO = np.stack([gL + gU, -gL * _sigmoid(O[..., 1]), gU * _sigmoid(O[..., 2])], -1).reshape(-1, 3)
    loss = w + np.maximum(-pnl - w, 0).sum() / ((1 - alpha) * M)
    return loss, net.backward(gO, cache), g_w


def train(S: np.ndarray, c: Contract, m: Market, iters: int = 1500, batch: int = 2000, lr: float = 3e-3,
          seed: int = 0, callback=None):
    """Adam avec taux décroissant ; w (≈ VaR) est optimisé conjointement."""
    X, Dc = features(S, c, m); net = BandNet(seed=seed)
    w = 0.8 * cvar(hedge_pnl(S, Dc, c, m))
    mom = {k: np.zeros_like(v) for k, v in net.P.items()}; sq = {k: np.zeros_like(v) for k, v in net.P.items()}
    mw = vw = 0.0; b1, b2 = 0.9, 0.999; rng = np.random.default_rng(seed); hist = []
    for it in range(1, iters + 1):
        idx = rng.choice(len(S), min(batch, len(S)), replace=False)
        loss, grad_, gw = run(net, X[idx], Dc[idx], S[idx], c, m, w)
        lr_t = lr * 0.1 ** (it / iters)
        for k in net.P:
            mom[k] = b1 * mom[k] + (1 - b1) * grad_[k]; sq[k] = b2 * sq[k] + (1 - b2) * grad_[k] ** 2
            net.P[k] -= lr_t * (mom[k] / (1 - b1 ** it)) / (np.sqrt(sq[k] / (1 - b2 ** it)) + 1e-8)
        mw = b1 * mw + (1 - b1) * gw; vw = b2 * vw + (1 - b2) * gw ** 2
        w -= 10 * lr_t * (mw / (1 - b1 ** it)) / (np.sqrt(vw / (1 - b2 ** it)) + 1e-8)
        hist.append(loss)
        if callback and it % 10 == 0:
            callback(it / iters)
    return net, np.array(hist)


def evaluate(net: BandNet, S: np.ndarray, c: Contract, m: Market):
    X, Dc = features(S, c, m)
    return run(net, X, Dc, S, c, m, grad=False)
