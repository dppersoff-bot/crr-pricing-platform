"""Arbres binomiaux : CRR, Jarrow-Rudd, Tian et Leisen-Reimer.

Options européennes et américaines, rendement de dividende continu, grecques
tirées de l'arbre, volatilité implicite et formule fermée vectorisée (utilisée
par les simulations de couverture).

Convention d'indices : le nœud (i, j) correspond à la date i·Δt après j hausses,
avec un cours S0·u^j·d^(i−j).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import exp, log, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln

METHODS = ("CRR", "JR", "Tian", "LR")
METHOD_LABELS = {
    "CRR": "Cox-Ross-Rubinstein (1979)",
    "JR": "Jarrow-Rudd (1983)",
    "Tian": "Tian (1993)",
    "LR": "Leisen-Reimer (1996)",
}


class ArbitrageError(ValueError):
    """Les paramètres de l'arbre violent la condition d'absence d'arbitrage d < R < u."""


@dataclass(frozen=True)
class Contract:
    """Option vanille sur une action versant un dividende continu."""

    S0: float = 100.0
    K: float = 95.0
    T: float = 1.0
    r: float = log(1.02) / 0.5            # 3,9605 % continu → R = 1,02 par semestre
    sigma: float = log(1.25) / sqrt(0.5)  # 31,5573 % → u = 1,25 par semestre
    q: float = 0.0                        # rendement de dividende continu
    kind: str = "call"                    # "call" ou "put"
    style: str = "european"               # "european" ou "american"

    def __post_init__(self):
        if self.kind not in ("call", "put"):
            raise ValueError("kind doit valoir 'call' ou 'put'")
        if self.style not in ("european", "american"):
            raise ValueError("style doit valoir 'european' ou 'american'")
        if min(self.S0, self.K, self.T, self.sigma) <= 0:
            raise ValueError("S0, K, T et sigma doivent être strictement positifs")

    def payoff(self, S):
        S = np.asarray(S, dtype=float)
        return np.maximum(S - self.K, 0.0) if self.kind == "call" else np.maximum(self.K - S, 0.0)


@dataclass(frozen=True)
class TreeParams:
    dt: float
    u: float
    d: float
    p: float        # probabilité risque-neutre de hausse
    R: float        # facteur de capitalisation sans risque sur une période, e^{rΔt}
    G: float        # croissance risque-neutre de l'action sur une période, e^{(r−q)Δt}


def _peizer_pratt(z: float, n: int) -> float:
    """Inversion de Peizer-Pratt (méthode 2) utilisée par Leisen-Reimer."""
    a = z / (n + 1 / 3 + 0.1 / (n + 1))
    return 0.5 + np.sign(z) * 0.5 * sqrt(1 - exp(-(a ** 2) * (n + 1 / 6)))


def tree_params(c: Contract, N: int, method: str = "CRR") -> TreeParams:
    """Facteurs u, d et probabilité p de l'arbre choisi."""
    if N < 1:
        raise ValueError("N doit être ≥ 1")
    dt = c.T / N
    R, G = exp(c.r * dt), exp((c.r - c.q) * dt)
    s = c.sigma
    if method == "CRR":
        u = exp(s * sqrt(dt)); d = 1 / u
    elif method == "JR":
        m = (c.r - c.q - 0.5 * s * s) * dt
        u = exp(m + s * sqrt(dt)); d = exp(m - s * sqrt(dt))
    elif method == "Tian":
        v = exp(s * s * dt)
        root = sqrt(v * v + 2 * v - 3)
        u = 0.5 * G * v * (v + 1 + root); d = 0.5 * G * v * (v + 1 - root)
    elif method == "LR":
        n = N if N % 2 == 1 else N + 1     # Leisen-Reimer est défini pour N impair
        d1 = (log(c.S0 / c.K) + (c.r - c.q + 0.5 * s * s) * c.T) / (s * sqrt(c.T))
        d2 = d1 - s * sqrt(c.T)
        p_, p_star = _peizer_pratt(d2, n), _peizer_pratt(d1, n)
        if n != N:
            dt = c.T / n; R, G = exp(c.r * dt), exp((c.r - c.q) * dt)
        if not (0 < p_ < 1):
            raise ArbitrageError("Leisen-Reimer : probabilité dégénérée pour ces paramètres (σ trop faible)")
        u = G * p_star / p_; d = (G - p_ * u) / (1 - p_)
        if not (np.isfinite(u) and np.isfinite(d) and 0 < d < G < u):
            raise ArbitrageError("Leisen-Reimer : facteurs u, d invalides pour ces paramètres (σ trop faible)")
        return TreeParams(dt, u, d, p_, R, G)
    else:
        raise ValueError(f"méthode inconnue : {method} (choisir parmi {METHODS})")
    if not (d < G < u):
        raise ArbitrageError(
            f"Absence d'arbitrage violée : il faut d < e^((r−q)Δt) < u, or d = {d:.5f}, "
            f"e^((r−q)Δt) = {G:.5f}, u = {u:.5f}. Augmenter σ ou N, ou baisser r.")
    return TreeParams(dt, u, d, (G - d) / (u - d), R, G)


def effective_steps(N: int, method: str) -> int:
    return N + 1 if method == "LR" and N % 2 == 0 else N


# ---------------------------------------------------------------------------
# Prix et grecques
# ---------------------------------------------------------------------------
def price(c: Contract, N: int, method: str = "CRR", return_greeks: bool = False):
    """Prix par induction arrière, mémoire O(N). Américain : exercice anticipé à chaque nœud."""
    tp = tree_params(c, N, method)
    n = effective_steps(N, method)
    j = np.arange(n + 1)
    S = c.S0 * tp.u ** j * tp.d ** (n - j)
    V = c.payoff(S)
    disc = 1 / tp.R
    keep = {n: V.copy()} if n <= 2 else {}
    for i in range(n - 1, -1, -1):
        V = disc * (tp.p * V[1:] + (1 - tp.p) * V[:-1])
        if c.style == "american":
            Si = c.S0 * tp.u ** np.arange(i + 1) * tp.d ** (i - np.arange(i + 1))
            V = np.maximum(V, c.payoff(Si))
        if return_greeks and i <= 2:
            keep[i] = V.copy()
    if not return_greeks:
        return float(V[0])
    if n < 2:
        raise ValueError("Les grecques demandent N ≥ 2")
    u, d = tp.u, tp.d
    S1 = c.S0 * np.array([d, u]); S2 = c.S0 * np.array([d * d, u * d, u * u])
    V1, V2 = keep[1], keep[2]
    delta = (V1[1] - V1[0]) / (S1[1] - S1[0])
    gamma = ((V2[2] - V2[1]) / (S2[2] - S2[1]) - (V2[1] - V2[0]) / (S2[1] - S2[0])) / (0.5 * (S2[2] - S2[0]))
    theta = (V2[1] - keep[0][0]) / (2 * tp.dt) if abs(u * d - 1) < 1e-12 else np.nan
    return {"price": float(V[0]), "delta": float(delta), "gamma": float(gamma), "theta": float(theta)}


def greeks(c: Contract, N: int = 500, method: str = "LR", bump: float = 1e-3) -> dict:
    """Delta, gamma et thêta lus dans l'arbre ; vega et rho par différences finies centrées."""
    g = price(c, N, method, return_greeks=True)
    if np.isnan(g["theta"]):   # arbre non centré : thêta par différence finie sur T
        h = min(1 / 365, c.T / 10)
        g["theta"] = -(price(replace(c, T=c.T + h), N, method) - price(replace(c, T=c.T - h), N, method)) / (2 * h)
    g["vega"] = (price(replace(c, sigma=c.sigma + bump), N, method)
                 - price(replace(c, sigma=c.sigma - bump), N, method)) / (2 * bump) / 100
    g["rho"] = (price(replace(c, r=c.r + bump), N, method)
                - price(replace(c, r=c.r - bump), N, method)) / (2 * bump) / 100
    return g


def implied_vol(target: float, c: Contract, N: int = 301, method: str = "LR",
                lo: float = 1e-3, hi: float = 5.0) -> float:
    """Volatilité implicite : le σ qui fait coller le prix de l'arbre à un prix observé (Brent)."""
    f = lambda s: price(replace(c, sigma=s), N, method) - target
    f_lo = None
    for cand in (lo, 0.01, 0.03, 0.05, 0.1, 0.2):      # plus petite vol admissible par l'arbre
        try:
            v = f(cand)
        except ArbitrageError:
            continue
        if np.isfinite(v):
            lo, f_lo = cand, v
            break
    if f_lo is None:
        raise ValueError("Aucune volatilité admissible trouvée pour l'arbre (taux trop élevé par rapport à σ).")
    f_hi = f(hi)
    if f_lo * f_hi > 0:
        raise ValueError("Prix hors des bornes atteignables (vérifier le prix, le type et les paramètres).")
    return brentq(f, lo, hi, xtol=1e-10)


# ---------------------------------------------------------------------------
# Arbre complet (affichage, couverture pédagogique)
# ---------------------------------------------------------------------------
def build_tree(c: Contract, N: int, method: str = "CRR") -> dict:
    """Arbre complet : cours S, valeur V, delta D, compte bancaire B, exercice anticipé E.

    Avec dividendes, le delta est ajusté (e^{−qΔt}) pour que la couverture reste
    autofinancée lorsque les dividendes sont réinvestis en actions.
    """
    if method == "LR" and N % 2 == 0:
        raise ValueError("Leisen-Reimer demande un N impair pour l'arbre complet")
    tp = tree_params(c, N, method)
    S = np.full((N + 1, N + 1), np.nan); V = S.copy(); D = S.copy(); B = S.copy()
    E = np.zeros((N + 1, N + 1), dtype=bool)
    for i in range(N + 1):
        j = np.arange(i + 1)
        S[i, :i + 1] = c.S0 * tp.u ** j * tp.d ** (i - j)
    V[N] = c.payoff(S[N]); E[N, :N + 1] = V[N, :N + 1] > 0
    qf = exp(-c.q * tp.dt)
    for i in range(N - 1, -1, -1):
        Vu, Vd = V[i + 1, 1:i + 2], V[i + 1, :i + 1]
        cont = (tp.p * Vu + (1 - tp.p) * Vd) / tp.R
        if c.style == "american":
            ex = c.payoff(S[i, :i + 1])
            E[i, :i + 1] = ex > cont + 1e-12
            V[i, :i + 1] = np.maximum(cont, ex)
        else:
            V[i, :i + 1] = cont
        D[i, :i + 1] = qf * (Vu - Vd) / (S[i + 1, 1:i + 2] - S[i + 1, :i + 1])
        B[i, :i + 1] = cont - D[i, :i + 1] * S[i, :i + 1]
    return dict(S=S, V=V, D=D, B=B, E=E, N=N, method=method, params=tp, contract=c)


# ---------------------------------------------------------------------------
# Formule fermée européenne vectorisée (Monte-Carlo de couverture)
# ---------------------------------------------------------------------------
def crr_value(S, n: int, K: float, sigma: float, dt: float, r: float, kind: str = "call", q: float = 0.0):
    """Valeur CRR européenne à n périodes de l'échéance, pour un tableau de cours S."""
    u = np.exp(sigma * np.sqrt(dt)); d = 1 / u
    G = np.exp((r - q) * dt); R = np.exp(r * dt); p = (G - d) / (u - d)
    if not (0 < p < 1):
        raise ArbitrageError(f"Absence d'arbitrage violée pour σ = {sigma:.4f} et Δt = {dt:.4f}")
    S = np.asarray(S, dtype=float)
    pay = (lambda x: np.maximum(x - K, 0)) if kind == "call" else (lambda x: np.maximum(K - x, 0))
    if n == 0:
        return pay(S)
    j = np.arange(n + 1)
    logw = gammaln(n + 1) - gammaln(j + 1) - gammaln(n - j + 1) + j * np.log(p) + (n - j) * np.log(1 - p)
    ST = S[..., None] * (u ** j * d ** (n - j))
    return (pay(ST) @ np.exp(logw)) / R ** n


def crr_delta(S, n: int, K: float, sigma: float, dt: float, r: float, kind: str = "call", q: float = 0.0):
    """Delta CRR quand il reste n périodes (vectorisé sur S)."""
    u = np.exp(sigma * np.sqrt(dt)); d = 1 / u
    S = np.asarray(S, dtype=float)
    Vu = crr_value(S * u, n - 1, K, sigma, dt, r, kind, q)
    Vd = crr_value(S * d, n - 1, K, sigma, dt, r, kind, q)
    return np.exp(-q * dt) * (Vu - Vd) / (S * (u - d))
