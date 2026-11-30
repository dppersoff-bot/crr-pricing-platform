"""Étude complète et reproductible : génère results/*.csv, results/summary.json et figures/*.png.

Usage :  python scripts/run_study.py            (≈ 10 minutes sur un portable)
         python scripts/run_study.py --quick    (version allégée, ≈ 2 minutes)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crr_platform import (METHODS, Contract, Market, bs_greeks, bs_price, build_tree, convergence_table, greeks,
                          hedge_pnl, hedge_table, implied_vol, price, richardson, risk_stats, simulate_paths)
from crr_platform import deep_hedging as DH
from crr_platform import garch as G
from crr_platform import hedging as H
from crr_platform import optimize as O
from crr_platform.market import cvar, fees_paid
from crr_platform.plotting import COLORS, METHOD_COLORS, apply_style

FIG, RES = ROOT / "figures", ROOT / "results"


def save(fig, name):
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight"); plt.close(fig)
    print(f"  figure  {name}")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(quick: bool = False):
    FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True); apply_style()
    t_start = time.time(); summary = {}
    c = Contract()
    summary["contract"] = asdict(c)

    # ------------------------------------------------------------------ 1. arbre du rapport
    log("1. Arbre à deux périodes et réplication")
    tr = build_tree(c, 2); Htab = hedge_table(tr)
    summary["hand_case"] = {"price_N2": float(tr["V"][0, 0]), "C_up": float(tr["V"][1, 1]), "C_down": float(tr["V"][1, 0]),
                            "delta0": float(tr["D"][0, 0]), "bank0": float(tr["B"][0, 0]), "u": tr["params"].u,
                            "d": tr["params"].d, "p": tr["params"].p, "max_replication_error": float(Htab["écart"].abs().max())}
    Htab.to_csv(RES / "replication_N2.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    S, V, D = tr["S"], tr["V"], tr["D"]
    for i in range(3):
        for j in range(i + 1):
            y = 2 * j - i
            if i < 2:
                for jj in (j, j + 1):
                    ax.plot([i, i + 1], [y, 2 * jj - (i + 1)], color=COLORS["grid"], lw=1.2, zorder=0)
            txt = f"S = {S[i, j]:.2f}\nC = {V[i, j]:.4f}" + (f"\nΔ = {D[i, j]:.4f}" if i < 2 else "")
            ax.text(i, y, txt, ha="center", va="center", fontsize=9,
                    bbox=dict(boxstyle="square,pad=0.4", fc="white", ec=COLORS["navy"] if i < 2 else COLORS["green"], lw=1))
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["t = 0", "t = 0,5", "t = 1"]); ax.set_yticks([])
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(-3, 3); ax.grid(False); ax.spines["left"].set_visible(False)
    ax.set_title("Arbre CRR à deux périodes (u = 1,25 ; d = 0,80 ; R = 1,02)")
    save(fig, "01_arbre_N2.png")

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
    for ax, (name, g) in zip(axes, Htab.groupby("chemin", sort=False)):
        x = np.arange(len(g))
        sh = np.where(g["actions après"].isna(), g["actions avant"], g["actions après"]) * g["cours"]
        ca = np.where(g["cash après"].isna(), g["cash avant"], g["cash après"])
        ax.bar(x - 0.18, sh, 0.36, color=COLORS["navy"], label="actions")
        ax.bar(x + 0.18, ca, 0.36, color=COLORS["red"], label="compte bancaire")
        ax.plot(x, g["portefeuille"], "o-", color="black", ms=4, lw=1.2, label="portefeuille")
        ax.plot(x, g["valeur option"], "s", ms=9, mfc="none", color=COLORS["gold"], mew=1.6, label="option / somme due")
        ax.axhline(0, color="black", lw=0.6); ax.set_xticks(x); ax.set_xticklabels(["0", "0,5", "1"])
        ax.set_title(f"chemin {name}")
    axes[0].set_ylabel("€"); axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle("Couverture autofinancée : le portefeuille réplique l'option à chaque nœud", y=1.03)
    save(fig, "02_replication.png")

    # ------------------------------------------------------------------ 2. convergence et méthodes
    log("2. Convergence des arbres vers Black-Scholes")
    Ns = np.unique(np.concatenate([np.arange(2, 120), np.geomspace(120, 2000, 50).astype(int)]))
    conv = convergence_table(c, Ns); conv.to_csv(RES / "convergence.csv", index=False)
    p_bs, d_bs = conv.attrs["price_bs"], conv.attrs["delta_bs"]
    err = {m: float(conv[(conv["méthode"] == m) & (conv["N"] >= 999)]["écart prix"].abs().iloc[0]) for m in METHODS}
    summary["convergence"] = {"price_bs": p_bs, "delta_bs": d_bs, "abs_error_N1000": err,
                              "richardson_LR_101": abs(richardson(c, 101) - p_bs)}
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for m in METHODS:
        sub = conv[conv["méthode"] == m]
        ax[0].loglog(sub["N"], sub["écart prix"].abs() + 1e-14, lw=0.9, color=METHOD_COLORS[m], label=m)
        ax[1].loglog(sub["N"], sub["écart delta"].abs() + 1e-14, lw=0.9, color=METHOD_COLORS[m], label=m)
    for a in ax:
        a.loglog(Ns, 1 / Ns, ":", color="gray", label="1/N"); a.loglog(Ns, 1 / Ns ** 2, "--", color="gray", label="1/N²")
        a.set_xlabel("nombre de périodes N"); a.legend(ncol=2)
    ax[0].set(title=f"Erreur de prix |arbre − BS|  (BS = {p_bs:.4f} €)", ylim=(1e-10, 1))
    ax[1].set(title=f"Erreur de delta initial  (N(d₁) = {d_bs:.4f})", ylim=(1e-10, 1))
    save(fig, "03_convergence_methodes.png")

    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    sub = conv[(conv["méthode"] == "CRR") & (conv["N"] <= 300)]
    ax[0].plot(sub["N"], sub["prix"], color=COLORS["navy"], lw=0.9, label="CRR")
    lr = conv[(conv["méthode"] == "LR") & (conv["N"] <= 300)]
    ax[0].plot(lr["N"], lr["prix"], color=COLORS["green"], lw=1.4, label="Leisen-Reimer")
    ax[0].axhline(p_bs, color=COLORS["gold"], ls="--", lw=1.2, label="Black-Scholes")
    ax[0].set(title="Prix du call selon N", xlabel="N", ylabel="€", ylim=(16.4, 17.8)); ax[0].legend()
    ax[1].plot(sub["N"], sub["delta"], color=COLORS["navy"], lw=0.9, label="CRR")
    ax[1].plot(lr["N"], lr["delta"], color=COLORS["green"], lw=1.4, label="Leisen-Reimer")
    ax[1].axhline(d_bs, color=COLORS["gold"], ls="--", lw=1.2, label="N(d₁)")
    ax[1].set(title="Delta initial selon N", xlabel="N", ylim=(0.64, 0.70)); ax[1].legend()
    save(fig, "04_prix_delta_N.png")

    # ------------------------------------------------------------------ 3. grecques, américain, vol implicite
    log("3. Grecques, options américaines, volatilité implicite")
    g_tree, g_bs = greeks(c, 1001, "LR"), bs_greeks(c.S0, c.K, c.T, c.r, c.sigma)
    gdf = pd.DataFrame({"arbre LR (N = 1001)": g_tree, "Black-Scholes": g_bs}).loc[["price", "delta", "gamma", "theta", "vega", "rho"]]
    gdf.to_csv(RES / "grecques.csv")
    ap = Contract(S0=100, K=100, T=1.0, r=0.05, sigma=0.25, kind="put", style="american")
    ep = replace(ap, style="european")
    amer = {"american_put": price(ap, 2001, "LR"), "european_put": price(ep, 2001, "LR")}
    amer["early_exercise_premium"] = amer["american_put"] - amer["european_put"]
    iv_target = 17.50
    summary["greeks"] = {k: {"tree": float(g_tree[k]), "bs": float(g_bs[k])} for k in ("delta", "gamma", "theta", "vega", "rho")}
    summary["american"] = amer
    summary["implied_vol"] = {"market_price": iv_target, "sigma": implied_vol(iv_target, c)}
    trA = build_tree(ap, 600, "CRR")
    bound_t, bound_S = [], []
    for i in range(trA["N"]):
        ex = trA["E"][i, :i + 1]
        if ex.any():
            bound_t.append(i * trA["params"].dt); bound_S.append(trA["S"][i, :i + 1][ex].max())
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    ax[0].plot(bound_t, bound_S, color=COLORS["red"], lw=1.4)
    ax[0].fill_between(bound_t, 40, bound_S, color=COLORS["red"], alpha=0.12, label="exercice immédiat optimal")
    ax[0].axhline(ap.K, color="gray", ls=":", label="K = 100")
    ax[0].set(title="Put américain : frontière d'exercice anticipé (CRR, N = 600)", xlabel="date (années)", ylabel="cours",
              ylim=(55, 105)); ax[0].legend(loc="lower right")
    Sg = np.linspace(60, 140, 81)
    am = [price(replace(ap, S0=s), 301, "LR") for s in Sg]; eu = [price(replace(ep, S0=s), 301, "LR") for s in Sg]
    ax[1].plot(Sg, am, color=COLORS["red"], lw=1.6, label="put américain")
    ax[1].plot(Sg, eu, color=COLORS["navy"], lw=1.2, label="put européen")
    ax[1].plot(Sg, np.maximum(ap.K - Sg, 0), ":", color="gray", label="valeur d'exercice")
    ax[1].set(title=f"Prime d'exercice anticipé à S₀ = 100 : {amer['early_exercise_premium']:.3f} €", xlabel="S₀"); ax[1].legend()
    save(fig, "05_put_americain.png")

    # ------------------------------------------------------------------ 4. couverture sous frictions
    log("4. Couverture CRR dans un marché de Heston avec frais")
    m = Market()
    M_opt, M_test, M_train = (2000, 20000, 8000) if quick else (4000, 50000, 20000)
    S_opt = simulate_paths(c, m, M_opt, seed=1)
    S_test = simulate_paths(c, m, M_test, seed=99)
    D_test = H.crr_deltas(S_test, c, m)
    pnl_frictionless = hedge_pnl(S_test, D_test, c, replace(m, cost=0.0))
    pnl_base = hedge_pnl(S_test, D_test, c, m)
    summary["market"] = asdict(m); summary["premium"] = float(price(c, m.N))
    summary["baseline"] = {"frictionless": risk_stats(pnl_frictionless), "with_costs": risk_stats(pnl_base)}
    fig, ax = plt.subplots(figsize=(10, 3.8))
    bins = np.linspace(-16, 8, 160)
    for x, lab, col in ((pnl_frictionless, "sans frais", COLORS["navy"]), (pnl_base, "frais 0,5 %", COLORS["red"])):
        ax.hist(x, bins=bins, density=True, alpha=0.35, color=col, label=f"{lab} — CVaR 95 % = {cvar(x):.2f} €")
        ax.axvline(-cvar(x), color=col, ls="--", lw=1)
    ax.axvline(0, color="black", lw=0.7)
    ax.set(title="P&L final du vendeur couvert en delta CRR (Heston, réajustement hebdomadaire)", xlabel="P&L actualisé (€)")
    ax.legend(); save(fig, "06_pnl_heston.png")

    log("   sensibilité à la fréquence de réajustement et aux frais")
    rows = []
    for N_reb in (4, 12, 26, 52, 104, 252):
        mm = replace(m, N=N_reb, substeps=max(1, 260 // N_reb))
        Ss = simulate_paths(c, mm, 6000 if quick else 12000, seed=7)
        Dd = H.crr_deltas(Ss, c, mm)
        for cost in (0.0, 0.001, 0.0025, 0.005):
            x = hedge_pnl(Ss, Dd, c, replace(mm, cost=cost))
            rows.append({"N": N_reb, "frais": cost, "CVaR 95 %": cvar(x), "écart-type": x.std(), "P&L moyen": x.mean()})
    sens = pd.DataFrame(rows); sens.to_csv(RES / "sensibilite_frequence_frais.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for cost, col in zip((0.0, 0.001, 0.0025, 0.005), (COLORS["navy"], COLORS["green"], COLORS["gold"], COLORS["red"])):
        sub = sens[sens["frais"] == cost]
        ax.plot(sub["N"], sub["CVaR 95 %"], "o-", color=col, lw=1.5, label=f"frais {cost * 100:.2f} %")
    ax.set(xscale="log", xlabel="nombre de réajustements par an", ylabel="CVaR 95 % (€)",
           title="Réajuster plus souvent : moins d'erreur de modèle, plus de frais")
    ax.set_xticks([4, 12, 26, 52, 104, 252]); ax.set_xticklabels(["4", "12", "26", "52", "104", "252"]); ax.legend()
    save(fig, "07_frequence_frais.png")

    # ------------------------------------------------------------------ 5. optimisation : grille, PSO, bayésien
    log("5. Optimisation de la stratégie à bande")
    J_grid = H.Objective(S_opt, c, m)
    theta_grid, val_grid, axes_g, Z = O.grid_search(J_grid, (21, 16) if not quick else (11, 8))
    budget, n_seeds = 60, (6 if quick else 20)
    bench, curves, thetas = [], {"PSO": [], "Bayésien": [], "Aléatoire": []}, {"PSO": [], "Bayésien": [], "Aléatoire": []}
    for sd in range(n_seeds):
        for name in ("PSO", "Bayésien", "Aléatoire"):
            f = H.Objective(S_opt, c, m)
            t0 = time.time()
            if name == "PSO":
                th, v, _ = O.pso(f, budget=budget, seed=sd)
            elif name == "Bayésien":
                th, v, _ = O.bayes_opt(f, budget=budget, seed=sd)
            else:
                rng = np.random.default_rng(sd)
                for _ in range(budget):
                    f(f.lb + rng.random(2) * (f.ub - f.lb))
                th, v = f.best()
            curves[name].append(f.curve()[:budget]); thetas[name].append(th)
            bench.append({"méthode": name, "graine": sd, "sigma_h": th[0], "h": th[1], "CVaR optimisation": v,
                          "temps (s)": time.time() - t0})
        log(f"   graine {sd + 1}/{n_seeds}")
    bench = pd.DataFrame(bench)
    log("   évaluation hors échantillon des réglages trouvés")
    bench["CVaR test"] = [cvar(hedge_pnl(S_test, H.band_strategy(S_test, c, m, r.sigma_h, r.h), c, m)) for r in bench.itertuples()]
    bench.to_csv(RES / "benchmark_optimiseurs.csv", index=False)
    tol = 0.02
    def evals_to(curve):
        hit = np.where(np.asarray(curve) <= val_grid + tol)[0]
        return int(hit[0] + 1) if len(hit) else np.nan
    opt_summary = {}
    for name in curves:
        b = bench[bench["méthode"] == name]
        e = [evals_to(cv) for cv in curves[name]]
        opt_summary[name] = {"cvar_opt_mean": float(b["CVaR optimisation"].mean()), "cvar_opt_std": float(b["CVaR optimisation"].std()),
                             "cvar_test_mean": float(b["CVaR test"].mean()), "cvar_test_std": float(b["CVaR test"].std()),
                             "success_rate": float(np.mean(~np.isnan(e))), "evals_to_grid_mean": float(np.nanmean(e)) if np.any(~np.isnan(e)) else None,
                             "time_mean_s": float(b["temps (s)"].mean())}
    summary["grid"] = {"sigma_h": float(theta_grid[0]), "h": float(theta_grid[1]), "cvar_opt": float(val_grid), "evals": J_grid.n_evals}
    summary["optimizers"] = opt_summary; summary["optimizer_budget"] = budget; summary["optimizer_seeds"] = n_seeds

    f_pso = H.Objective(S_opt, c, m); th_pso, _, hist_pso = O.pso(f_pso, budget=budget, seed=0)
    f_bo = H.Objective(S_opt, c, m); th_bo, _, gp = O.bayes_opt(f_bo, budget=budget, seed=0)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for a, title in zip(ax, ("PSO : trajectoire de l'essaim", "Optimisation bayésienne : points choisis par EI")):
        cs = a.contourf(axes_g[0] * 100, axes_g[1], Z, levels=30, cmap="viridis_r")
        a.plot(c.sigma * 100, 0, "w*", ms=14, mec="black", label="delta CRR classique")
        a.plot(theta_grid[0] * 100, theta_grid[1], "X", color=COLORS["red"], ms=11, mec="white", label="optimum de la grille")
        a.set(xlabel="σ_h (%)", ylabel="demi-largeur de bande h", title=title)
    fig.colorbar(cs, ax=ax, label="CVaR 95 % (€)", shrink=0.9)
    cm = plt.cm.autumn(np.linspace(0, 1, len(hist_pso)))
    for k, pos in enumerate(hist_pso):
        ax[0].scatter(pos[:, 0] * 100, pos[:, 1], color=cm[k], edgecolor="black", s=22, zorder=3)
    Xb = np.array(f_bo.X)
    ax[1].scatter(Xb[:8, 0] * 100, Xb[:8, 1], color="white", edgecolor="black", s=24, zorder=3, label="plan initial")
    ax[1].scatter(Xb[8:, 0] * 100, Xb[8:, 1], c=np.arange(len(Xb) - 8), cmap="autumn", edgecolor="black", s=24, zorder=3, label="choix EI")
    ax[0].legend(loc="upper right", fontsize=7); ax[1].legend(loc="upper right", fontsize=7)
    save(fig, "08_paysage_optimisation.png")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    pal = {"PSO": COLORS["violet"], "Bayésien": COLORS["gold"], "Aléatoire": COLORS["gray"]}
    for name in curves:
        A = np.array(curves[name]); x = np.arange(1, A.shape[1] + 1)
        ax[0].plot(x, np.median(A, 0), color=pal[name], lw=2, label=f"{name} (médiane)")
        ax[0].fill_between(x, np.quantile(A, 0.1, 0), np.quantile(A, 0.9, 0), color=pal[name], alpha=0.15)
    ax[0].axhline(val_grid, color="black", ls="--", lw=1, label=f"grille ({J_grid.n_evals} évaluations)")
    ax[0].set(title=f"Meilleure CVaR trouvée ({n_seeds} graines, bande 10-90 %)", xlabel="évaluations", ylabel="CVaR (€)",
              ylim=(val_grid - 0.1, val_grid + 0.9)); ax[0].legend()
    data = [bench[bench["méthode"] == n]["CVaR test"] for n in ("Aléatoire", "PSO", "Bayésien")]
    bp = ax[1].boxplot(data, widths=0.5, patch_artist=True)
    for patch, n in zip(bp["boxes"], ("Aléatoire", "PSO", "Bayésien")):
        patch.set_facecolor(pal[n]); patch.set_alpha(0.6)
    ax[1].set_xticks([1, 2, 3]); ax[1].set_xticklabels(["Aléatoire", "PSO", "Bayésien"])
    ax[1].set(title=f"CVaR hors échantillon des réglages trouvés ({budget} évaluations)", ylabel="CVaR test (€)")
    save(fig, "09_benchmark_optimiseurs.png")

    # ------------------------------------------------------------------ 6. deep hedging
    log("6. Deep hedging (entraînement)")
    S_train = simulate_paths(c, m, M_train, seed=11)
    t0 = time.time()
    net, loss_hist = DH.train(S_train, c, m, iters=500 if quick else 1500, batch=2000)
    summary["deep_hedging_train_s"] = time.time() - t0
    (RES / "models").mkdir(exist_ok=True); net.save(RES / "models" / "deep_hedging_heston.npz")
    pnl_dh, D_dh = DH.evaluate(net, S_test, c, m)

    th_bo_test = bench[(bench["méthode"] == "Bayésien") & (bench["graine"] == 0)][["sigma_h", "h"]].values[0]
    th_pso_test = bench[(bench["méthode"] == "PSO") & (bench["graine"] == 0)][["sigma_h", "h"]].values[0]
    sig_L = H.leland_sigma(c, m)
    strategies = {
        "Delta CRR": D_test,
        f"Leland (σ = {sig_L:.1%})": H.crr_deltas(S_test, c, m, sig_L),
        "Bande optimisée PSO": H.band_strategy(S_test, c, m, *th_pso_test),
        "Bande optimisée bayésien": H.band_strategy(S_test, c, m, *th_bo_test),
        "Deep hedging": D_dh,
    }
    comp = []
    for name, Dm in strategies.items():
        x = hedge_pnl(S_test, Dm, c, m); st = risk_stats(x)
        comp.append({"stratégie": name, **st, "frais payés": fees_paid(S_test, Dm, c, m)})
    comp = pd.DataFrame(comp)
    comp["gain CVaR vs delta CRR"] = 1 - comp["CVaR 95 %"] / comp.loc[0, "CVaR 95 %"]
    comp.to_csv(RES / "comparaison_heston.csv", index=False)
    summary["comparison_heston"] = comp.set_index("stratégie").to_dict(orient="index")
    summary["sigma_leland"] = sig_L

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
    ax[0].plot(loss_hist, color=COLORS["grid"], lw=0.5)
    ax[0].plot(pd.Series(loss_hist).rolling(50, min_periods=1).mean(), color=COLORS["violet"], lw=2)
    ax[0].axhline(cvar(hedge_pnl(S_train, H.crr_deltas(S_train, c, m), c, m)), color=COLORS["red"], ls="--", lw=1, label="delta CRR")
    ax[0].set(title="Apprentissage (CVaR par lot)", xlabel="itération", ylabel="€"); ax[0].legend()
    Sg = np.linspace(65, 150, 200)
    for a, wk in zip(ax[1:], (26, 48)):
        Dg = H.crr_deltas(Sg[:, None].repeat(m.N + 1, 1), c, m)[:, wk]
        for vr, col, lab in ((0.0, COLORS["violet"], "vol réalisée = σ"), (0.4, COLORS["gold"], "vol réalisée = 1,4 σ")):
            Xg = np.stack([np.full_like(Sg, wk / m.N), np.log(Sg / c.K) / 0.3, Dg, np.full_like(Sg, vr)], -1)[None]
            Lg, Ug = net.bands(Xg, Dg[None])
            a.fill_between(Sg, Lg[0], Ug[0], color=col, alpha=0.35, lw=0, label=f"bande apprise ({lab})")
        a.plot(Sg, Dg, color="black", lw=1.2, label="delta CRR")
        a.axvline(c.K, color="gray", ls=":"); a.set(title=f"Bande apprise, semaine {wk}/52", xlabel="cours")
    ax[1].set_ylabel("actions détenues"); ax[1].legend(fontsize=7, loc="upper left")
    save(fig, "10_deep_hedging.png")

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    pal2 = [COLORS["red"], COLORS["gray"], COLORS["violet"], COLORS["gold"], COLORS["green"]]
    bins = np.linspace(-14, 7, 150)
    for (name, Dm), col in zip(strategies.items(), pal2):
        x = hedge_pnl(S_test, Dm, c, m)
        ax[0].hist(x, bins=bins, density=True, histtype="step", lw=1.5, color=col, label=name)
        ax[0].axvline(-cvar(x), color=col, ls=":", lw=1)
    ax[0].axvline(0, color="black", lw=0.7)
    ax[0].set(title=f"P&L hors échantillon ({M_test:,} trajectoires ; pointillés : −CVaR)".replace(",", " "), xlabel="€"); ax[0].legend(fontsize=8)
    ax[1].barh(comp["stratégie"], comp["CVaR 95 %"], color=pal2, height=0.6)
    for yy, v in enumerate(comp["CVaR 95 %"]):
        ax[1].text(v + 0.05, yy, f"{v:.2f} €", va="center", fontsize=9)
    ax[1].invert_yaxis(); ax[1].set(title="CVaR 95 % (plus bas = mieux)", xlim=(0, comp["CVaR 95 %"].max() * 1.2))
    ax[1].grid(axis="y", visible=False)
    save(fig, "11_comparaison_strategies.png")

    # ------------------------------------------------------------------ 7. robustesse
    log("7. Robustesse : stratégies figées testées dans d'autres marchés")
    markets = {"Heston (entraînement)": m,
               "Bates (Heston + sauts)": replace(m, jump_intensity=1.0, jump_mean=-0.08, jump_std=0.08),
               "GJR-GARCH": replace(m, model="gjr"),
               "Black-Scholes (GBM)": replace(m, model="gbm")}
    rob = []
    for mk_name, mk in markets.items():
        Sx = S_test if mk is m else simulate_paths(c, mk, M_test // 2, seed=2026)
        Dx = H.crr_deltas(Sx, c, mk)
        cand = {"Delta CRR": Dx, "Leland": H.crr_deltas(Sx, c, mk, sig_L),
                "Bande optimisée PSO": H.band_strategy(Sx, c, mk, *th_pso_test),
                "Bande optimisée bayésien": H.band_strategy(Sx, c, mk, *th_bo_test),
                "Deep hedging": DH.evaluate(net, Sx, c, mk)[1]}
        for sname, Dm in cand.items():
            rob.append({"marché": mk_name, "stratégie": sname, "CVaR 95 %": cvar(hedge_pnl(Sx, Dm, c, mk))})
    rob = pd.DataFrame(rob)
    rob["gain vs delta CRR"] = rob.groupby("marché")["CVaR 95 %"].transform(lambda s: 1 - s / s.iloc[0])
    rob.to_csv(RES / "robustesse.csv", index=False)
    summary["robustness"] = {mk: rob[rob["marché"] == mk].set_index("stratégie")["CVaR 95 %"].to_dict() for mk in markets}
    piv = rob.pivot(index="marché", columns="stratégie", values="CVaR 95 %").loc[list(markets)][list(cand)]
    fig, ax = plt.subplots(figsize=(12, 4))
    piv.plot.bar(ax=ax, color=pal2, rot=0, width=0.8)
    ax.set(title="CVaR 95 % des stratégies réglées dans Heston, testées dans d'autres marchés", ylabel="€", xlabel="")
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1)); ax.grid(axis="x", visible=False)
    save(fig, "12_robustesse.png")

    # ------------------------------------------------------------------ 8. GJR-GARCH
    log("8. GARCH vs GJR-GARCH (série de démonstration)")
    prices = G.simulate_prices(seed=3)
    prices.rename("close").to_frame().rename_axis("date").to_csv(ROOT / "data" / "sample_prices.csv")
    res = G.compare(prices)
    path, sig_g = G.forecast(res["best"], res["r_pct"], c.T)
    sig_hist = float(res["r_pct"].std() * np.sqrt(252) / 100)
    keys = ["mu", "omega", "alpha", "gamma", "beta", "persistance", "vol long terme", "demi-vie (jours)", "log-vraisemblance", "AIC", "BIC"]
    pd.DataFrame({"GARCH(1,1)": [res["garch"][k] for k in keys], "GJR-GARCH": [res["gjr"][k] for k in keys]}, index=keys).to_csv(RES / "garch.csv")
    summary["garch"] = {"LR": res["LR"], "p_value": res["p_value"], "best": res["best_name"], "sigma_forecast": sig_g,
                        "sigma_hist": sig_hist, "gamma": res["gjr"]["gamma"], "true_params": {"alpha": 0.02, "gamma": 0.15, "beta": 0.88}}
    _, s2g = G.variance_filter(res["garch"]["params"], res["r_pct"]); _, s2j = G.variance_filter(res["gjr"]["params"], res["r_pct"])
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1.4, 1, 1]})
    ax[0].plot(prices.index[1:], np.sqrt(s2j * 252) / 100, color=COLORS["gold"], lw=0.7, label="GJR-GARCH")
    ax[0].plot(prices.index[1:], np.sqrt(s2g * 252) / 100, color=COLORS["navy"], lw=0.5, alpha=0.7, label="GARCH(1,1)")
    ax[0].axhline(sig_hist, color="gray", ls=":", label="historique")
    ax[0].set(title="Volatilité conditionnelle annualisée"); ax[0].legend(fontsize=7)
    eg = np.linspace(-5, 5, 201); s2bar = res["r_pct"].var()
    for fit_, col, lab in ((res["garch"], COLORS["navy"], "GARCH(1,1)"), (res["gjr"], COLORS["gold"], "GJR-GARCH")):
        ax[1].plot(eg, fit_["omega"] + (fit_["alpha"] + fit_["gamma"] * (eg < 0)) * eg ** 2 + fit_["beta"] * s2bar, color=col, lw=1.6, label=lab)
    ax[1].set(title=f"Courbe d'impact des nouvelles (LR = {res['LR']:.0f})", xlabel="choc de la veille (%)"); ax[1].legend()
    ax[2].plot(np.arange(1, len(path) + 1), np.sqrt(path * 252) / 100, color=COLORS["gold"], lw=1.6, label="prévision")
    ax[2].axhline(sig_g, color=COLORS["gold"], ls="--", label=f"σ CRR = {sig_g:.2%}")
    ax[2].axhline(sig_hist, color="gray", ls=":", label=f"historique = {sig_hist:.2%}")
    ax[2].set(title="Volatilité prévue sur 1 an", xlabel="jours"); ax[2].legend(fontsize=8)
    save(fig, "13_gjr_garch.png")

    summary["runtime_s"] = time.time() - t_start; summary["quick"] = quick
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float))
    log(f"Terminé en {summary['runtime_s'] / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
