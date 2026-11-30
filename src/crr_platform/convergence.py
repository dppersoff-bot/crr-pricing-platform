"""Convergence des arbres vers Black-Scholes et accélération."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .black_scholes import bs_delta, bs_price
from .lattice import ArbitrageError, Contract, price


def convergence_table(c: Contract, Ns, methods=("CRR", "JR", "Tian", "LR")) -> pd.DataFrame:
    """Prix et delta initiaux par méthode et par N, avec les écarts à Black-Scholes (européen)."""
    ce = replace(c, style="european")
    p_bs = float(bs_price(c.S0, c.K, c.T, c.r, c.sigma, c.kind, c.q))
    d_bs = float(bs_delta(c.S0, c.K, c.T, c.r, c.sigma, c.kind, c.q))
    rows = []
    for m in methods:
        for n in Ns:
            n = int(n)
            if m == "LR" and n % 2 == 0:
                continue
            try:
                g = price(ce, n, m, return_greeks=True) if n >= 2 else {"price": price(ce, n, m), "delta": np.nan}
            except ArbitrageError:
                continue
            rows.append({"méthode": m, "N": n, "prix": g["price"], "delta": g["delta"],
                         "écart prix": g["price"] - p_bs, "écart delta": g["delta"] - d_bs})
    df = pd.DataFrame(rows)
    df.attrs.update(price_bs=p_bs, delta_bs=d_bs)
    return df


def odd_even_average(c: Contract, N: int, method: str = "CRR") -> float:
    """Moyenne des prix à N et N+1 : supprime l'essentiel de l'oscillation pair/impair de CRR."""
    return 0.5 * (price(c, N, method) + price(c, N + 1, method))


def richardson(c: Contract, N: int, method: str = "LR") -> float:
    """Extrapolation de Richardson pour une erreur en 1/N² (Leisen-Reimer) : (4·V(2N) − V(N)) / 3."""
    n1 = N if method != "LR" or N % 2 else N + 1
    n2 = 2 * n1 + (1 if method == "LR" else 0)
    v1, v2 = price(c, n1, method), price(c, n2, method)
    k = (n2 / n1) ** 2
    return (k * v2 - v1) / (k - 1)
