"""Formules fermées de Black-Scholes-Merton (avec rendement de dividende continu q)."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _d1d2(S, K, tau, r, sigma, q=0.0):
    S = np.asarray(S, dtype=float)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return d1, d1 - sigma * np.sqrt(tau)


def bs_price(S, K, tau, r, sigma, kind="call", q=0.0):
    d1, d2 = _d1d2(S, K, tau, r, sigma, q)
    if kind == "call":
        return S * np.exp(-q * tau) * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)
    return K * np.exp(-r * tau) * norm.cdf(-d2) - S * np.exp(-q * tau) * norm.cdf(-d1)


def bs_delta(S, K, tau, r, sigma, kind="call", q=0.0):
    d1, _ = _d1d2(S, K, tau, r, sigma, q)
    return np.exp(-q * tau) * (norm.cdf(d1) if kind == "call" else norm.cdf(d1) - 1.0)


def bs_greeks(S, K, tau, r, sigma, kind="call", q=0.0) -> dict:
    """Prix, delta, gamma, vega (pour 1 point de vol), thêta (par an), rho (pour 1 point de taux)."""
    d1, d2 = _d1d2(S, K, tau, r, sigma, q)
    pdf = norm.pdf(d1); eq, er = np.exp(-q * tau), np.exp(-r * tau)
    gamma = eq * pdf / (S * sigma * np.sqrt(tau))
    vega = S * eq * pdf * np.sqrt(tau) / 100
    if kind == "call":
        theta = -S * eq * pdf * sigma / (2 * np.sqrt(tau)) - r * K * er * norm.cdf(d2) + q * S * eq * norm.cdf(d1)
        rho = K * tau * er * norm.cdf(d2) / 100
    else:
        theta = -S * eq * pdf * sigma / (2 * np.sqrt(tau)) + r * K * er * norm.cdf(-d2) - q * S * eq * norm.cdf(-d1)
        rho = -K * tau * er * norm.cdf(-d2) / 100
    return {"price": float(bs_price(S, K, tau, r, sigma, kind, q)), "delta": float(bs_delta(S, K, tau, r, sigma, kind, q)),
            "gamma": float(gamma), "vega": float(vega), "theta": float(theta), "rho": float(rho)}
