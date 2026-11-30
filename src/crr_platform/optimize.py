"""Optimiseurs boîte noire : grille, PSO et optimisation bayésienne (processus gaussien + EI).

Tous travaillent en coordonnées normalisées dans [0, 1]^d et appellent un objectif
qui expose `lb`, `ub` et `n_evals` (voir `hedging.Objective`).
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import norm, qmc


def grid_search(f, n_per_dim=(21, 16)):
    axes = [np.linspace(f.lb[k], f.ub[k], n) for k, n in enumerate(n_per_dim)]
    Z = np.array([[f(np.array([a, b])) for a in axes[0]] for b in axes[1]])
    theta, val = f.best()
    return theta, val, axes, Z


def pso(f, budget: int = 60, n_particles: int = 10, w: float = 0.7, c1: float = 1.5, c2: float = 1.5,
        seed: int = 0, callback=None):
    """Optimisation par essaim particulaire (Kennedy & Eberhart, 1995), inertie constante."""
    rng = np.random.default_rng(seed); dim = len(f.lb)
    to_x = lambda z: f.lb + z * (f.ub - f.lb)
    z = rng.random((n_particles, dim)); vel = 0.1 * rng.standard_normal((n_particles, dim))
    pbest = z.copy(); pval = np.array([f(to_x(zi)) for zi in z])
    g = pbest[pval.argmin()].copy(); history = [to_x(z).copy()]
    while f.n_evals + n_particles <= budget:
        r1, r2 = rng.random((2, n_particles, dim))
        vel = w * vel + c1 * r1 * (pbest - z) + c2 * r2 * (g - z)
        z = np.clip(z + vel, 0, 1)
        val = np.array([f(to_x(zi)) for zi in z])
        better = val < pval; pbest[better], pval[better] = z[better], val[better]
        g = pbest[pval.argmin()].copy(); history.append(to_x(z).copy())
        if callback:
            callback(f.n_evals / budget)
    return to_x(g), float(pval.min()), history


def bayes_opt(f, budget: int = 60, n_init: int = 8, xi: float = 0.01, seed: int = 0, n_candidates: int = 4000,
              callback=None):
    """Optimisation bayésienne : processus gaussien (Matérn 5/2 + bruit blanc) et amélioration espérée
    (Jones, Schonlau & Welch, 1998). Recommande le point évalué de plus faible moyenne a posteriori."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    rng = np.random.default_rng(seed); dim = len(f.lb)
    to_x = lambda z: f.lb + z * (f.ub - f.lb)
    Z = list(qmc.LatinHypercube(d=dim, seed=seed).random(n_init))
    y = [f(to_x(z)) for z in Z]
    kernel = ConstantKernel(1.0) * Matern(length_scale=[0.3] * dim, nu=2.5) + WhiteKernel(1e-3)
    gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=2, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while f.n_evals < budget:
            gp.fit(np.array(Z), np.array(y))
            cand = rng.random((n_candidates, dim))
            mu, s = gp.predict(cand, return_std=True)
            best = min(y); s = np.maximum(s, 1e-9); u = (best - mu - xi) / s
            ei = (best - mu - xi) * norm.cdf(u) + s * norm.pdf(u)
            z_next = cand[ei.argmax()]; Z.append(z_next); y.append(f(to_x(z_next)))
            if callback:
                callback(f.n_evals / budget)
        gp.fit(np.array(Z), np.array(y))
        i = int(gp.predict(np.array(Z)).argmin())
    return to_x(Z[i]), float(y[i]), gp
