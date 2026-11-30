"""GARCH(1,1) et GJR-GARCH(1,1,1) : estimation par maximum de vraisemblance, test du rapport
de vraisemblance, prévision de la volatilité sur la durée de vie d'une option."""
from __future__ import annotations

from math import log, sqrt

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

PARAM_NAMES = ("mu", "omega", "alpha", "gamma", "beta")


def log_returns_pct(prices: pd.Series) -> np.ndarray:
    return 100 * np.log(prices.astype(float)).diff().dropna().values


def variance_filter(params, r_pct: np.ndarray):
    mu, omega, alpha, gamma, beta = params
    eps = r_pct - mu; s2 = np.empty_like(r_pct); s2[0] = r_pct.var()
    for t in range(1, len(r_pct)):
        s2[t] = omega + (alpha + gamma * (eps[t - 1] < 0)) * eps[t - 1] ** 2 + beta * s2[t - 1]
    return eps, s2


def _neg_loglik(params, r_pct):
    mu, omega, alpha, gamma, beta = params
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + gamma < 0 or alpha + gamma / 2 + beta >= 0.9999:
        return 1e10
    eps, s2 = variance_filter(params, r_pct)
    return 0.5 * np.sum(np.log(2 * np.pi) + np.log(s2) + eps ** 2 / s2)


def fit(r_pct: np.ndarray, asymmetric: bool = True) -> dict:
    """Maximum de vraisemblance gaussien (L-BFGS-B). Rendements en pourcentage."""
    x0 = [r_pct.mean(), 0.05 * r_pct.var(), 0.05, 0.10 if asymmetric else 0.0, 0.85]
    bounds = [(None, None), (1e-6, None), (0, 1), (-0.5, 1) if asymmetric else (0, 0), (0, 1)]
    res = minimize(_neg_loglik, x0, args=(r_pct,), method="L-BFGS-B", bounds=bounds)
    p = res.x; ll = -res.fun; k = 5 if asymmetric else 4
    phi = p[2] + p[3] / 2 + p[4]
    out = dict(zip(PARAM_NAMES, p))
    out.update({"persistance": phi, "vol long terme": sqrt(p[1] / (1 - phi) * 252) / 100,
                "demi-vie (jours)": log(0.5) / log(phi), "log-vraisemblance": ll, "AIC": 2 * k - 2 * ll,
                "BIC": k * log(len(r_pct)) - 2 * ll, "params": p, "converged": bool(res.success)})
    return out


def compare(prices: pd.Series) -> dict:
    """Estime GARCH(1,1) et GJR-GARCH et choisit par test du rapport de vraisemblance (H0 : γ = 0)."""
    r = log_returns_pct(prices)
    g, gj = fit(r, False), fit(r, True)
    LR = max(0.0, 2 * (gj["log-vraisemblance"] - g["log-vraisemblance"]))
    pval = float(1 - chi2.cdf(LR, 1))
    best = gj if pval < 0.05 else g
    return {"r_pct": r, "garch": g, "gjr": gj, "LR": LR, "p_value": pval, "best": best,
            "best_name": "GJR-GARCH" if best is gj else "GARCH(1,1)"}


def forecast(fit_: dict, r_pct: np.ndarray, T: float):
    """Variance quotidienne prévue sur H = 252·T jours et volatilité annualisée moyenne (σ pour CRR)."""
    mu, omega, alpha, gamma, beta = fit_["params"]; phi = fit_["persistance"]
    eps, s2 = variance_filter(fit_["params"], r_pct)
    s2bar = omega / (1 - phi)
    s2_next = omega + (alpha + gamma * (eps[-1] < 0)) * eps[-1] ** 2 + beta * s2[-1]
    H = max(1, int(round(252 * T))); h = np.arange(1, H + 1)
    path = s2bar + phi ** (h - 1) * (s2_next - s2bar)
    return path, float(np.sqrt(path.mean() * 252) / 100)


def simulate_prices(n: int = 2600, mu=0.03, omega=0.03, alpha=0.02, gamma=0.15, beta=0.88, S0=100.0,
                    seed: int = 3, start: str = "2016-01-04") -> pd.Series:
    """Série de cours quotidiens GJR-GARCH (démonstration et tests)."""
    rng = np.random.default_rng(seed)
    s2 = omega / (1 - alpha - gamma / 2 - beta); eps = 0.0; r = np.empty(n)
    for t in range(n):
        if t:
            s2 = omega + (alpha + gamma * (eps < 0)) * eps ** 2 + beta * s2
        eps = np.sqrt(s2) * rng.standard_normal(); r[t] = mu + eps
    idx = pd.bdate_range(start, periods=n + 1)
    return pd.Series(S0 * np.exp(np.concatenate([[0], np.cumsum(r / 100)])), index=idx, name="close")


def read_prices_csv(file) -> pd.Series:
    """Lit un CSV de cours (date + clôture). Séparateur , ou ; décimales . ou , dates ISO ou jj/mm/aaaa."""
    df = pd.read_csv(file, sep=None, engine="python")
    cols = {c.lower().strip(): c for c in df.columns}
    dcol = next((cols[k] for k in ("date", "datetime", "time", "jour") if k in cols), df.columns[0])
    ccol = next((cols[k] for k in ("close", "adj close", "cloture", "clôture", "price", "prix", "cours") if k in cols),
                df.columns[-1])
    raw = df[dcol].astype(str).str.strip()
    iso = raw.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.9
    dates = pd.to_datetime(raw, errors="coerce", dayfirst=not iso)
    values = pd.to_numeric(df[ccol].astype(str).str.replace(",", ".").str.replace(" ", ""), errors="coerce").values
    s = pd.Series(values, index=dates)
    s = s[s.index.notna()].dropna().sort_index()
    s = s[s > 0]
    if len(s) < 250:
        raise ValueError("Il faut au moins 250 cours de clôture positifs.")
    return s
