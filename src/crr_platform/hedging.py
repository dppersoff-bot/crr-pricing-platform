"""Stratégies de couverture paramétriques et fonction objectif à optimiser."""
from __future__ import annotations

from math import exp, pi, sqrt

import numpy as np

from .lattice import ArbitrageError, Contract, crr_delta
from .market import Market, cvar, hedge_pnl


def crr_deltas(S: np.ndarray, c: Contract, m: Market, sigma_h: float | None = None) -> np.ndarray:
    """Delta CRR (arbre de N pas, volatilité sigma_h) à chaque date de couverture et pour chaque trajectoire."""
    s = c.sigma if sigma_h is None else sigma_h
    dt = c.T / m.N
    return np.stack([crr_delta(S[:, t], m.N - t, c.K, s, dt, c.r, c.kind, c.q) for t in range(m.N)], 1)


def band_holdings(target: np.ndarray, h: float, growth: float = 1.0) -> np.ndarray:
    """Bande de non-transaction (Whalley & Wilmott, 1997) : on ne réajuste que si la position sort de
    [cible − h, cible + h], et seulement jusqu'au bord de la bande."""
    D = np.empty_like(target); prev = np.zeros(len(target))
    for t in range(target.shape[1]):
        prev = np.clip(prev * (growth if t else 1.0), target[:, t] - h, target[:, t] + h)
        D[:, t] = prev
    return D


def band_strategy(S, c: Contract, m: Market, sigma_h: float, h: float) -> np.ndarray:
    return band_holdings(crr_deltas(S, c, m, sigma_h), h, exp(c.q * c.T / m.N))


def leland_sigma(c: Contract, m: Market) -> float:
    """Volatilité ajustée de Leland (1985) : σ·sqrt(1 + sqrt(2/π)·k / (σ·sqrt(Δt))), k = frais aller-retour."""
    k = 2 * m.cost; dt = c.T / m.N
    return c.sigma * sqrt(1 + sqrt(2 / pi) * k / (c.sigma * sqrt(dt)))


def sigma_floor(c: Contract, m: Market) -> float:
    """Plus petite volatilité de couverture qui respecte l'absence d'arbitrage sur l'arbre des dates de couverture."""
    return 1.02 * abs(c.r - c.q) * sqrt(c.T / m.N) + 1e-4


class Objective:
    """J(σ_h, h) = CVaR 95 % du P&L de la stratégie à bande, sur un jeu fixe de trajectoires.

    Les mêmes trajectoires servent à tous les candidats (nombres aléatoires communs), ce qui rend
    J déterministe et les comparaisons entre réglages significatives. L'historique des évaluations
    est conservé pour comparer les optimiseurs à budget égal.
    """

    def __init__(self, S: np.ndarray, c: Contract, m: Market, bounds=None, alpha: float = 0.95):
        self.S, self.c, self.m, self.alpha = S, c, m, alpha
        if bounds is None:
            bounds = (np.array([max(0.4 * c.sigma, sigma_floor(c, m)), 0.0]), np.array([2.2 * c.sigma, 0.15]))
        self.lb, self.ub = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
        self.X, self.y = [], []

    def __call__(self, theta) -> float:
        theta = np.clip(np.asarray(theta, float), self.lb, self.ub)
        try:
            D = band_strategy(self.S, self.c, self.m, theta[0], theta[1])
            v = cvar(hedge_pnl(self.S, D, self.c, self.m), self.alpha)
        except ArbitrageError:
            v = np.inf
        if not np.isfinite(v):
            v = 1e6
        self.X.append(theta.copy()); self.y.append(v)
        return v

    @property
    def n_evals(self) -> int:
        return len(self.y)

    def best(self):
        i = int(np.argmin(self.y)); return self.X[i], self.y[i]

    def curve(self) -> np.ndarray:
        return np.minimum.accumulate(self.y)
