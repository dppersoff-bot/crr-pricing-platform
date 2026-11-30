"""Marchés simulés et P&L de la couverture d'une option vendue.

Trois dynamiques sont disponibles pour tester la couverture hors du monde CRR :
  - "gbm"    : mouvement brownien géométrique (le monde de Black-Scholes) ;
  - "heston" : volatilité stochastique corrélée au cours, avec sauts optionnels (modèle de Bates) ;
  - "gjr"    : rendements quotidiens GJR-GARCH(1,1,1) (grappes de volatilité et effet de levier).

Toutes les trajectoires sont simulées sous la mesure risque-neutre (dérive r − q),
le vendeur réajuste sa couverture aux N dates et paie des frais proportionnels.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, log

import numpy as np

from .lattice import Contract, price


@dataclass(frozen=True)
class Market:
    N: int = 52                      # dates de réajustement
    cost: float = 0.005              # frais proportionnels au montant échangé
    model: str = "heston"            # "gbm", "heston" ou "gjr"
    vol_long: float | None = None    # volatilité de long terme (None = σ du contrat)
    # Heston / Bates
    kappa: float = 2.0
    xi: float = 0.5
    rho: float = -0.7
    jump_intensity: float = 0.0      # nombre moyen de sauts par an
    jump_mean: float = -0.10         # moyenne du log-saut
    jump_std: float = 0.10           # écart-type du log-saut
    substeps: int = 5                # pas de simulation entre deux réajustements
    # GJR-GARCH (paramètres quotidiens, ω recalé sur vol_long)
    gjr_alpha: float = 0.02
    gjr_gamma: float = 0.15
    gjr_beta: float = 0.88

    def long_vol(self, c: Contract) -> float:
        return self.vol_long if self.vol_long is not None else c.sigma


def simulate_paths(c: Contract, m: Market, M: int, seed: int) -> np.ndarray:
    """Cours aux N+1 dates de couverture, tableau (M, N+1)."""
    if m.model == "gbm":
        return _gbm(c, m, M, seed)
    if m.model == "heston":
        return _heston(c, m, M, seed)
    if m.model == "gjr":
        return _gjr(c, m, M, seed)
    raise ValueError(f"modèle inconnu : {m.model}")


def _gbm(c, m, M, seed):
    rng = np.random.default_rng(seed); dt = c.T / m.N; s = m.long_vol(c)
    z = rng.standard_normal((M, m.N))
    lr = (c.r - c.q - 0.5 * s * s) * dt + s * np.sqrt(dt) * z
    return c.S0 * np.exp(np.concatenate([np.zeros((M, 1)), np.cumsum(lr, 1)], 1))


def _heston(c, m, M, seed):
    """Schéma d'Euler « full truncation » (Lord, Koekkoek & van Dijk, 2010), sauts de Merton optionnels."""
    rng = np.random.default_rng(seed)
    theta = m.long_vol(c) ** 2; h = c.T / m.N / m.substeps
    k_j = exp(m.jump_mean + 0.5 * m.jump_std ** 2) - 1
    S = np.full(M, float(c.S0)); v = np.full(M, theta)
    out = np.empty((M, m.N + 1)); out[:, 0] = c.S0
    for i in range(m.N):
        for _ in range(m.substeps):
            z1 = rng.standard_normal(M); z2 = m.rho * z1 + np.sqrt(1 - m.rho ** 2) * rng.standard_normal(M)
            vp = np.maximum(v, 0.0)
            lr = (c.r - c.q - m.jump_intensity * k_j - 0.5 * vp) * h + np.sqrt(vp * h) * z1
            if m.jump_intensity > 0:
                nj = rng.poisson(m.jump_intensity * h, M)
                lr += nj * m.jump_mean + np.sqrt(nj) * m.jump_std * rng.standard_normal(M)
            S = S * np.exp(lr)
            v = v + m.kappa * (theta - vp) * h + m.xi * np.sqrt(vp * h) * z2
        out[:, i + 1] = S
    return out


def _gjr(c, m, M, seed):
    """Rendements quotidiens GJR-GARCH ; ω recalé pour que la volatilité de long terme vaille vol_long."""
    rng = np.random.default_rng(seed)
    days_per_step = max(1, int(round(252 * c.T / m.N)))
    n_days = days_per_step * m.N; h = c.T / n_days
    phi = m.gjr_alpha + m.gjr_gamma / 2 + m.gjr_beta
    if phi >= 1:
        raise ValueError("Processus GJR-GARCH non stationnaire (α + γ/2 + β ≥ 1)")
    var_long = m.long_vol(c) ** 2 * h                 # variance quotidienne de long terme
    omega = var_long * (1 - phi)
    s2 = np.full(M, var_long); eps = np.zeros(M); logS = np.full(M, log(c.S0))
    out = np.empty((M, m.N + 1)); out[:, 0] = c.S0
    for dday in range(1, n_days + 1):
        s2 = omega + (m.gjr_alpha + m.gjr_gamma * (eps < 0)) * eps ** 2 + m.gjr_beta * s2
        eps = np.sqrt(s2) * rng.standard_normal(M)
        logS += (c.r - c.q) * h - 0.5 * s2 + eps
        if dday % days_per_step == 0:
            out[:, dday // days_per_step] = np.exp(logS)
    return out


# ---------------------------------------------------------------------------
# P&L du vendeur
# ---------------------------------------------------------------------------
def discount_factors(c: Contract, m: Market) -> np.ndarray:
    return np.exp(-c.r * (c.T / m.N) * np.arange(m.N + 1))


def premium(c: Contract, m: Market) -> float:
    """Prime encaissée : prix CRR européen sur l'arbre des dates de couverture."""
    from dataclasses import replace
    return price(replace(c, style="european"), m.N, "CRR")


def hedge_pnl(S: np.ndarray, D: np.ndarray, c: Contract, m: Market, prem: float | None = None) -> np.ndarray:
    """P&L actualisé : prime + gains de la position (dividendes réinvestis) − frais − somme due.

    D[:, t] est le nombre d'actions détenu entre t et t+1 ; la position est ouverte à t = 0
    et liquidée à l'échéance (frais compris).
    """
    disc = discount_factors(c, m); St = S * disc; g = exp(c.q * c.T / m.N)
    gains = (D * (g * St[:, 1:] - St[:, :-1])).sum(1)
    Df = np.concatenate([np.zeros((len(S), 1)), D, np.zeros((len(S), 1))], 1)
    Df[:, 1:-1] = D
    trade = np.diff(Df, axis=1)
    trade[:, 1:] = Df[:, 2:] - g * Df[:, 1:-1]        # les dividendes réinvestis s'ajoutent à la position
    fees = m.cost * (np.abs(trade) * St).sum(1)
    prem = premium(c, m) if prem is None else prem
    return prem + gains - fees - c.payoff(S[:, -1]) * disc[-1]


def fees_paid(S: np.ndarray, D: np.ndarray, c: Contract, m: Market) -> float:
    disc = discount_factors(c, m); g = exp(c.q * c.T / m.N)
    Df = np.concatenate([np.zeros((len(S), 1)), D, np.zeros((len(S), 1))], 1)
    trade = np.diff(Df, axis=1); trade[:, 1:] = Df[:, 2:] - g * Df[:, 1:-1]
    return float((m.cost * np.abs(trade) * S * disc).sum(1).mean())


# ---------------------------------------------------------------------------
# Mesures de risque
# ---------------------------------------------------------------------------
def cvar(pnl: np.ndarray, alpha: float = 0.95) -> float:
    """CVaR : perte moyenne dans les (1 − α) pires scénarios (Rockafellar & Uryasev, 2000)."""
    q = np.quantile(pnl, 1 - alpha)
    return float(-pnl[pnl <= q].mean())


def risk_stats(pnl: np.ndarray) -> dict:
    return {"CVaR 95 %": cvar(pnl), "VaR 95 %": float(-np.quantile(pnl, 0.05)), "P&L moyen": float(pnl.mean()),
            "écart-type": float(pnl.std()), "proba de perte": float((pnl < 0).mean())}
