"""CRR Pricing Platform — interface Streamlit.

Lancement :  streamlit run app.py
"""
from __future__ import annotations

import logging
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from crr_platform import (METHOD_LABELS, METHODS, ArbitrageError, Contract, Market, bs_greeks, bs_price,
                          build_tree, convergence_table, greeks, hedge_pnl, hedge_table, implied_vol, price,
                          risk_stats, simulate_paths, tree_frame)
from crr_platform import deep_hedging as DH
from crr_platform import garch as G
from crr_platform import hedging as HG
from crr_platform import optimize as OPT
from crr_platform.market import cvar, fees_paid

# =============================================================================
# Style
# =============================================================================
BG, PANEL, LINE, TEXT, MUTED = "#0A0C10", "#11141A", "#1E232C", "#E7E9EE", "#8A93A3"
GOLD, GREEN, RED, BLUE, VIOLET = "#D9B45A", "#3CCB7F", "#E5484D", "#4C8DF6", "#9D7BEA"
MCOL = {"CRR": GOLD, "JR": BLUE, "Tian": VIOLET, "LR": GREEN}

st.set_page_config(page_title="CRR Pricing Platform", layout="wide", initial_sidebar_state="expanded")
st.markdown(f"""
<style>
html, body, [class*="css"], .stApp, input, textarea, select, button, label, p, span, div, li, td, th {{
    font-family: Arial, Helvetica, sans-serif !important; }}
* {{ border-radius: 0 !important; box-shadow: none !important; }}
.stApp {{ background: {BG}; }}
[data-testid="stSidebar"] {{ background: {PANEL}; border-right: 1px solid {LINE}; }}
[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{ visibility: hidden; height: 0; }}
h1, h2, h3, h4, .pp-title {{ font-family: "Arial Black", Arial, sans-serif !important; letter-spacing: -0.01em; color: {TEXT}; }}
h1 {{ font-size: 1.9rem !important; }} h3 {{ font-size: 0.95rem !important; margin-top: 0.8rem; }}
.pp-sub {{ color: {MUTED}; font-size: 0.8rem; margin-top: -0.4rem; margin-bottom: 1.2rem; text-transform: uppercase; letter-spacing: 0.08em; }}
.pp-label {{ color: {MUTED}; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.09em; margin-bottom: 0.15rem; }}
.pp-kpi {{ border-left: 2px solid {GOLD}; background: {PANEL}; padding: 0.65rem 0.85rem; margin-bottom: 0.6rem; }}
.pp-kpi .v {{ font-family: "Arial Black", Arial, sans-serif; font-size: 1.35rem; color: {TEXT}; line-height: 1.2; }}
.pp-kpi .d {{ color: {MUTED}; font-size: 0.76rem; }}
.pp-note {{ color: {MUTED}; font-size: 0.82rem; border-left: 1px solid {LINE}; padding-left: 0.7rem; margin: 0.4rem 0 1rem 0; }}
.pp-ok {{ color: {GREEN}; }} .pp-bad {{ color: {RED}; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 0; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ padding: 0.6rem 1.1rem; color: {MUTED}; text-transform: uppercase; font-size: 0.76rem; letter-spacing: 0.08em; }}
.stTabs [aria-selected="true"] {{ color: {TEXT}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {GOLD}; }}
.stButton > button, .stDownloadButton > button {{ background: {PANEL}; color: {TEXT}; border: 1px solid {LINE}; text-transform: uppercase; font-size: 0.74rem; letter-spacing: 0.08em; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: {GOLD}; color: {GOLD}; }}
.stButton > button[kind="primary"] {{ background: {GOLD}; color: {BG}; border-color: {GOLD}; font-weight: 700; }}
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; }}
</style>
""", unsafe_allow_html=True)

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "axes.edgecolor": LINE,
    "axes.labelcolor": MUTED, "axes.titlecolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
    "grid.color": LINE, "grid.linewidth": 0.6, "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 140,
})


def kpi(col, label, value, detail=""):
    col.markdown(f'<div class="pp-kpi"><div class="pp-label">{label}</div><div class="v">{value}</div>'
                 f'<div class="d">{detail}</div></div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="pp-note">{text}</div>', unsafe_allow_html=True)


def h3(text):
    st.markdown(f"<h3>{text}</h3>", unsafe_allow_html=True)


def fmt(x, d=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def table(df: pd.DataFrame, decimals: int = 4):
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].round(decimals)
    st.dataframe(out, hide_index=True)


# =============================================================================
# Barre latérale
# =============================================================================
DEFAULTS = {"kind": "Call", "style": "Européenne", "method": "CRR", "S0": 100.0, "K": 95.0, "T": 1.0,
            "r_pct": 3.9605, "q_pct": 0.0, "sigma_pct": 31.5573, "N": 2}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def load_case():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def set_sigma(value_pct: float):
    st.session_state["sigma_pct"] = round(float(value_pct), 4)


with st.sidebar:
    st.markdown('<div class="pp-title" style="font-size:1.05rem;margin-bottom:0.8rem;">CONTRAT</div>', unsafe_allow_html=True)
    st.radio("Type", ["Call", "Put"], key="kind", horizontal=True)
    st.radio("Exercice", ["Européenne", "Américaine"], key="style", horizontal=True)
    st.number_input("Cours initial S0", key="S0", min_value=0.01, step=1.0, format="%.2f")
    st.number_input("Prix d'exercice K", key="K", min_value=0.01, step=1.0, format="%.2f")
    st.number_input("Échéance T (années)", key="T", min_value=0.01, max_value=30.0, step=0.25, format="%.2f")
    st.number_input("Taux sans risque r (% continu)", key="r_pct", min_value=-5.0, max_value=30.0, step=0.25, format="%.4f")
    st.number_input("Dividende q (% continu)", key="q_pct", min_value=0.0, max_value=20.0, step=0.25, format="%.2f")
    st.number_input("Volatilité σ (% annuel)", key="sigma_pct", min_value=0.5, max_value=300.0, step=1.0, format="%.4f")
    st.markdown('<div class="pp-title" style="font-size:1.05rem;margin:1rem 0 0.6rem 0;">ARBRE</div>', unsafe_allow_html=True)
    st.selectbox("Méthode", list(METHODS), key="method", format_func=lambda m: METHOD_LABELS[m])
    st.number_input("Nombre de périodes N", key="N", min_value=1, max_value=5000, step=1)
    st.button("Charger le cas du rapport", on_click=load_case)
    note("Cas du rapport : call européen, S0 = 100, K = 95, T = 1 an, u = 1,25, d = 0,80, R = 1,02 par semestre, N = 2.")

contract = Contract(S0=float(st.session_state.S0), K=float(st.session_state.K), T=float(st.session_state.T),
                    r=float(st.session_state.r_pct) / 100, q=float(st.session_state.q_pct) / 100,
                    sigma=float(st.session_state.sigma_pct) / 100, kind=st.session_state.kind.lower(),
                    style="american" if st.session_state.style == "Américaine" else "european")
method = st.session_state.method
N = int(st.session_state.N)
N_eff = N + 1 if method == "LR" and N % 2 == 0 else N

# =============================================================================
# En-tête
# =============================================================================
st.markdown("<h1>CRR PRICING PLATFORM</h1>", unsafe_allow_html=True)
st.markdown('<div class="pp-sub">Arbres binomiaux · couverture autofinancée · convergence · couverture optimisée sous frictions</div>',
            unsafe_allow_html=True)

try:
    res_main = price(contract, max(N_eff, 2), method, return_greeks=True)
    p_main = price(contract, N, method)
except ArbitrageError as e:
    st.error(str(e)); st.stop()

ref = bs_greeks(contract.S0, contract.K, contract.T, contract.r, contract.sigma, contract.kind, contract.q)
c1, c2, c3, c4, c5 = st.columns(5)
kpi(c1, f"Prix · {method} · N = {N_eff}", fmt(p_main, 4), f"{contract.kind} {'américain' if contract.style == 'american' else 'européen'}")
kpi(c2, "Delta (arbre)", fmt(res_main.get("delta"), 4), f"BS : {fmt(ref['delta'], 4)}")
kpi(c3, "Gamma (arbre)", fmt(res_main.get("gamma"), 5), f"BS : {fmt(ref['gamma'], 5)}")
kpi(c4, "Black-Scholes européen", fmt(ref["price"], 4), f"écart : {fmt(p_main - ref['price'], 4)}")
if contract.style == "american":
    eu = price(replace(contract, style="european"), N, method)
    kpi(c5, "Prime d'exercice anticipé", fmt(p_main - eu, 4), f"européen même arbre : {fmt(eu, 4)}")
else:
    kpi(c5, "Thêta (par an)", fmt(res_main.get("theta"), 4), f"BS : {fmt(ref['theta'], 4)}")

tabs = st.tabs(["Prix et arbre", "Couverture", "Convergence", "Grecques et vol implicite", "Monde réel", "Volatilité GARCH"])

# =============================================================================
# 1. Prix et arbre
# =============================================================================
with tabs[0]:
    left, right = st.columns([1.35, 1])
    with left:
        h3("ARBRE BINOMIAL")
        if N_eff > 8:
            note(f"N = {N_eff} : l'arbre contient {(N_eff + 1) * (N_eff + 2) // 2:,} nœuds ; le dessin est limité à N ≤ 8.".replace(",", " "))
        else:
            tr = build_tree(contract, N_eff, method)
            S_, V_, D_, E_ = tr["S"], tr["V"], tr["D"], tr["E"]
            fig, ax = plt.subplots(figsize=(7.2, 0.6 + 0.62 * (N_eff + 2)))
            for i in range(N_eff + 1):
                for j in range(i + 1):
                    y = 2 * j - i
                    if i < N_eff:
                        for jj in (j, j + 1):
                            ax.plot([i, i + 1], [y, 2 * jj - (i + 1)], color=LINE, lw=1, zorder=0)
                    lab = f"{S_[i, j]:.2f}\n{V_[i, j]:.4f}" + (f"\nΔ {D_[i, j]:.3f}" if i < N_eff and N_eff <= 5 else "")
                    ec = RED if (i < N_eff and E_[i, j]) else (GOLD if i == 0 else (GREEN if i == N_eff else LINE))
                    ax.text(i, y, lab, ha="center", va="center", fontsize=7.5 if N_eff <= 4 else 6.3, color=TEXT,
                            bbox=dict(boxstyle="square,pad=0.35", fc=PANEL, ec=ec, lw=0.9))
            ax.set_xticks(range(N_eff + 1)); ax.set_xticklabels([f"{i * tr['params'].dt:.2f}" for i in range(N_eff + 1)])
            ax.set_xlabel("date (années)"); ax.set_yticks([]); ax.grid(False); ax.spines["left"].set_visible(False)
            ax.set_xlim(-0.6, N_eff + 0.6); ax.set_ylim(-N_eff - 1, N_eff + 1)
            ax.set_title("cours / valeur" + (" / delta" if N_eff <= 5 else "") + ("  (rouge : exercice anticipé)" if contract.style == "american" else ""))
            show(fig)
            p_ = tr["params"]
            note(f"u = {p_.u:.5f} · d = {p_.d:.5f} · p = {p_.p:.5f} · e^(rΔt) = {p_.R:.5f} · Δt = {p_.dt:.4f} an")
    with right:
        h3("PRIX SELON LE COURS INITIAL")
        Sg = np.linspace(contract.S0 * 0.4, contract.S0 * 1.8, 90)
        vals = [price(replace(contract, S0=float(s)), min(N_eff, 400), method) for s in Sg]
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        ax.plot(Sg, contract.payoff(Sg), color=MUTED, lw=1, ls="--", label="valeur d'exercice")
        ax.plot(Sg, vals, color=GOLD, lw=1.6, label=f"{method}, N = {min(N_eff, 400)}")
        ax.plot(Sg, bs_price(Sg, contract.K, contract.T, contract.r, contract.sigma, contract.kind, contract.q), color=BLUE, lw=1, label="Black-Scholes européen")
        ax.axvline(contract.S0, color=LINE, lw=1); ax.set_xlabel("S0"); ax.set_ylabel("prix"); ax.legend()
        show(fig)
        h3("PRIX SELON LA VOLATILITÉ")
        sg = np.linspace(max(0.02, contract.sigma * 0.2), contract.sigma * 2.2, 50)
        vv = []
        for s in sg:
            try:
                vv.append(price(replace(contract, sigma=float(s)), min(N_eff, 300), method))
            except ArbitrageError:
                vv.append(np.nan)
        fig, ax = plt.subplots(figsize=(5.2, 2.5))
        ax.plot(sg * 100, vv, color=GOLD, lw=1.6); ax.axvline(contract.sigma * 100, color=MUTED, lw=1, ls=":")
        ax.set_xlabel("σ (%)"); ax.set_ylabel("prix")
        show(fig)
    h3("NŒUDS DE L'ARBRE")
    if N_eff <= 300:
        df_nodes = tree_frame(build_tree(contract, N_eff, method))
        table(df_nodes, 6)
        st.download_button("Exporter l'arbre (CSV)", df_nodes.to_csv(index=False).encode("utf-8"), "arbre.csv", "text/csv")
    else:
        note("Tableau des nœuds affiché pour N ≤ 300.")


# =============================================================================
# 2. Couverture autofinancée
# =============================================================================
def render_hedge(tr, n_h):
    H = hedge_table(tr)
    max_err = float(H["écart"].abs().max())
    a, b, c_ = st.columns(3)
    kpi(a, "Chemins rejoués", f"{2 ** n_h}", f"arbre {tr['method']} à N = {n_h}")
    kpi(b, "Écart max portefeuille / option", f"{max_err:.1e}", "à chaque nœud et à l'échéance")
    status = '<span class="pp-ok">RÉPLICATION EXACTE</span>' if max_err < 1e-8 else '<span class="pp-bad">ÉCART DÉTECTÉ</span>'
    kpi(c_, "Contrôle", status, "autofinancement vérifié")
    sel = st.selectbox("Chemin (H = hausse, B = baisse)", list(H["chemin"].unique()), index=0)
    g = H[H["chemin"] == sel].reset_index(drop=True)
    left, right = st.columns([1, 1.15])
    with left:
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        x = np.arange(len(g))
        shares = np.where(g["actions après"].isna(), g["actions avant"], g["actions après"]) * g["cours"]
        cash = np.where(g["cash après"].isna(), g["cash avant"], g["cash après"])
        ax.bar(x - 0.18, shares, 0.36, color=BLUE, label="actions")
        ax.bar(x + 0.18, cash, 0.36, color=RED, label="compte bancaire")
        ax.plot(x, g["portefeuille"], color=TEXT, marker="o", ms=4, lw=1.2, label="portefeuille")
        ax.plot(x, g["valeur option"], color=GOLD, marker="s", ms=7, mfc="none", lw=0, label="option / somme due")
        ax.axhline(0, color=MUTED, lw=0.6); ax.set_xticks(x); ax.set_xticklabels([f"{t:.2f}" for t in g["date"]])
        lo_ = min(0.0, float(np.nanmin(cash)), float(g["portefeuille"].min())); hi_ = max(float(np.nanmax(shares)), float(g["portefeuille"].max()))
        ax.set_ylim(lo_ - 0.05 * (hi_ - lo_), hi_ + 0.45 * (hi_ - lo_))
        ax.set_xlabel("date (années)"); ax.set_title(f"chemin {sel}"); ax.legend(loc="upper left", ncol=2)
        show(fig)
    with right:
        table(g[["date", "cours", "actions avant", "actions échangées", "flux de cash", "actions après", "cash après",
                 "portefeuille", "valeur option", "écart"]], 4)
    with st.expander("Tous les chemins"):
        table(H, 4)
        st.download_button("Exporter la couverture (CSV)", H.to_csv(index=False).encode("utf-8"), "couverture.csv", "text/csv")
    note("À chaque date, l'achat ou la vente d'actions est financé par le compte bancaire, et les dividendes sont réinvestis : "
         "aucune somme n'est ajoutée ni retirée. À l'échéance, le portefeuille vaut exactement la somme due dans chaque scénario.")


with tabs[1]:
    n_h = min(N_eff, 6)
    if method == "LR" and n_h % 2 == 0:
        n_h -= 1
    if N_eff > n_h:
        note(f"Le tableau rejoue les 2^N chemins : il est affiché pour N = {n_h} (au lieu de {N_eff}) pour rester lisible.")
    if contract.style == "american":
        note("La réplication chemin par chemin est présentée pour l'option européenne de mêmes caractéristiques.")
    try:
        tr_h = build_tree(replace(contract, style="european"), n_h, method)
    except (ArbitrageError, ValueError) as e:
        st.error(f"Arbre réduit à N = {n_h} : {e}"); tr_h = None
    if tr_h is not None:
        render_hedge(tr_h, n_h)

# =============================================================================
# 3. Convergence
# =============================================================================
with tabs[2]:
    a1, a2 = st.columns([1, 2])
    N_max = a1.select_slider("N maximal", options=[100, 200, 500, 1000, 2000], value=500)
    meths = a2.multiselect("Méthodes", list(METHODS), default=list(METHODS), format_func=lambda m: METHOD_LABELS[m])
    if not meths:
        st.error("Choisir au moins une méthode.")
    else:
        Ns = np.unique(np.concatenate([np.arange(2, min(N_max, 120) + 1), np.geomspace(120, N_max, 60).astype(int)])) if N_max > 120 else np.arange(2, N_max + 1)
        conv = convergence_table(contract, Ns, tuple(meths))
        if conv.empty:
            st.error("Aucun N valide : la condition d'absence d'arbitrage n'est jamais respectée.")
        else:
            cols = st.columns(len(meths))
            for col, m_ in zip(cols, meths):
                sub = conv[conv["méthode"] == m_]
                if len(sub):
                    last = sub.iloc[-1]
                    kpi(col, f"{m_} · N = {int(last['N'])}", fmt(last["écart prix"], 6), f"écart delta {fmt(last['écart delta'], 6)}")
            fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
            for m_ in meths:
                sub = conv[conv["méthode"] == m_]
                axs[0].plot(sub["N"], sub["prix"], color=MCOL[m_], lw=0.9, label=m_)
                axs[1].plot(sub["N"], sub["delta"], color=MCOL[m_], lw=0.9, label=m_)
                axs[2].loglog(sub["N"], sub["écart prix"].abs() + 1e-14, color=MCOL[m_], lw=0.8, label=m_)
            axs[0].axhline(conv.attrs["price_bs"], color=TEXT, lw=0.8, ls="--", label="BS")
            axs[1].axhline(conv.attrs["delta_bs"], color=TEXT, lw=0.8, ls="--", label="N(d1)")
            axs[2].loglog(conv["N"].unique(), 1 / conv["N"].unique(), color=MUTED, lw=1, ls=":", label="1/N")
            axs[2].loglog(conv["N"].unique(), 1 / conv["N"].unique() ** 2, color=MUTED, lw=1, ls="--", label="1/N²")
            axs[0].set(xscale="log", xlabel="N", title="prix"); axs[1].set(xscale="log", xlabel="N", title="delta initial")
            axs[2].set(xlabel="N", title="|écart de prix| (log-log)")
            for a in axs:
                a.legend()
            fig.tight_layout(); show(fig)
            note("CRR, Jarrow-Rudd et Tian convergent en 1/N avec des oscillations dues à la position de K par rapport aux nœuds "
                 "terminaux. Leisen-Reimer place K au centre de l'arbre et converge en 1/N², sans oscillation.")
            with st.expander("Données"):
                table(conv, 8)
                st.download_button("Exporter (CSV)", conv.to_csv(index=False).encode("utf-8"), "convergence.csv", "text/csv")

# =============================================================================
# 4. Grecques et volatilité implicite
# =============================================================================
with tabs[3]:
    h3("GRECQUES")
    try:
        g_tree = greeks(contract, 501, "LR" if contract.style == "european" else "CRR")
        rows = [{"grecque": k, "arbre (N = 501)": g_tree[k], "Black-Scholes européen": ref[k]}
                for k in ("price", "delta", "gamma", "theta", "vega", "rho")]
        df_g = pd.DataFrame(rows); df_g["grecque"] = ["prix", "delta", "gamma", "thêta (par an)", "vega (1 pt de vol)", "rho (1 pt de taux)"]
        table(df_g, 6)
    except ArbitrageError as e:
        st.error(str(e))
    h3("VOLATILITÉ IMPLICITE")
    note("Le σ qui fait coller le prix de l'arbre à un prix observé sur le marché (méthode de Brent).")
    v1, v2 = st.columns(2)
    target = v1.number_input("Prix observé de l'option", min_value=0.0001, value=float(round(p_main, 4)), step=0.1, format="%.4f")
    try:
        iv = implied_vol(target, contract, 301, "LR" if contract.style == "european" else "CRR")
        kpi(v2, "Volatilité implicite", f"{fmt(iv * 100, 3)} %", f"σ du contrat : {fmt(contract.sigma * 100, 3)} %")
        st.button(f"Utiliser σ = {fmt(iv * 100, 3)} % dans la plateforme", on_click=set_sigma, args=(iv * 100,), key="use_iv")
    except (ValueError, ArbitrageError) as e:
        v2.error(str(e))
    h3("DELTA ET GAMMA SELON LE COURS")
    Sg = np.linspace(contract.S0 * 0.5, contract.S0 * 1.6, 70)
    gs = [price(replace(contract, S0=float(s)), 201, "CRR", return_greeks=True) for s in Sg]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3))
    axs[0].plot(Sg, [x["delta"] for x in gs], color=GOLD, lw=1.6, label="arbre")
    axs[0].plot(Sg, [bs_greeks(s, contract.K, contract.T, contract.r, contract.sigma, contract.kind, contract.q)["delta"] for s in Sg], color=BLUE, lw=1, ls="--", label="BS")
    axs[1].plot(Sg, [x["gamma"] for x in gs], color=GOLD, lw=1.6, label="arbre")
    axs[1].plot(Sg, [bs_greeks(s, contract.K, contract.T, contract.r, contract.sigma, contract.kind, contract.q)["gamma"] for s in Sg], color=BLUE, lw=1, ls="--", label="BS")
    axs[0].set(title="delta", xlabel="cours"); axs[1].set(title="gamma", xlabel="cours")
    axs[0].legend(); axs[1].legend(); fig.tight_layout(); show(fig)


# =============================================================================
# 5. Monde réel
# =============================================================================
@st.cache_data(show_spinner=False)
def cached_paths(c: Contract, m: Market, M: int, seed: int) -> np.ndarray:
    return simulate_paths(c, m, M, seed)


with tabs[4]:
    note("Le marché n'obéit plus à CRR : volatilité stochastique, sauts ou grappes de volatilité, réajustement discret et frais. "
         "On mesure la perte moyenne du vendeur dans les 5 % pires scénarios (CVaR 95 %), puis on cherche à la réduire.")
    hedge_c = replace(contract, style="european")
    p1, p2, p3, p4, p5 = st.columns(5)
    model_lbl = p1.selectbox("Marché simulé", ["Heston", "Bates (Heston + sauts)", "GJR-GARCH", "Black-Scholes"], index=0)
    freq = p2.selectbox("Réajustement", ["hebdomadaire (52)", "bimensuel (26)", "mensuel (12)"], index=0)
    cost_pct = p3.number_input("Frais (%)", min_value=0.0, max_value=5.0, value=0.5, step=0.1, format="%.2f")
    rho = p4.slider("Corrélation ρ (Heston)", -0.95, 0.95, -0.7, 0.05)
    M_test = p5.selectbox("Trajectoires de test", [5000, 10000, 20000], index=1)
    N_reb = {"hebdomadaire (52)": 52, "bimensuel (26)": 26, "mensuel (12)": 12}[freq]
    model = {"Heston": "heston", "Bates (Heston + sauts)": "heston", "GJR-GARCH": "gjr", "Black-Scholes": "gbm"}[model_lbl]
    market = Market(N=N_reb, cost=cost_pct / 100, model=model, rho=rho, substeps=max(1, 260 // N_reb))
    if model_lbl.startswith("Bates"):
        market = replace(market, jump_intensity=1.0, jump_mean=-0.08, jump_std=0.08)
    valid = True
    try:
        price(hedge_c, market.N, "CRR")
    except ArbitrageError as e:
        st.error(str(e)); valid = False

    if valid:
        with st.spinner("Simulation des trajectoires"):
            S_opt = cached_paths(hedge_c, market, 2000, 1)
            S_test = cached_paths(hedge_c, market, int(M_test), 99)
        key = (hedge_c, market, int(M_test))
        store = st.session_state.setdefault("results", {})
        if store.get("_key") != key:
            store.clear(); store["_key"] = key

        D_base = HG.crr_deltas(S_test, hedge_c, market)
        pnl_base = hedge_pnl(S_test, D_base, hedge_c, market)
        sig_L = HG.leland_sigma(hedge_c, market)
        try:
            D_L = HG.crr_deltas(S_test, hedge_c, market, sig_L)
            strategies = {"Delta CRR": (hedge_pnl(S_test, D_base, hedge_c, market), fees_paid(S_test, D_base, hedge_c, market), f"σ = {hedge_c.sigma:.1%}"),
                          "Leland": (hedge_pnl(S_test, D_L, hedge_c, market), fees_paid(S_test, D_L, hedge_c, market), f"σ = {sig_L:.1%}")}
        except ArbitrageError:
            strategies = {"Delta CRR": (pnl_base, fees_paid(S_test, D_base, hedge_c, market), f"σ = {hedge_c.sigma:.1%}")}

        h3("STRATÉGIE À BANDE · RÉGLAGE MANUEL")
        note("σ_h : volatilité utilisée pour calculer le delta (plus haut = couverture plus prudente). "
             "h : demi-largeur de la bande dans laquelle on ne réajuste pas (économise des frais).")
        sig_pct = hedge_c.sigma * 100
        sig_lo = round(max(1.0, sig_pct * 0.4, HG.sigma_floor(hedge_c, market) * 100 + 0.1), 1)
        sig_lo = min(sig_lo, round(sig_pct, 1)); sig_hi = round(max(sig_pct * 2.2, sig_pct + 5.0), 1)
        m1, m2 = st.columns(2)
        sig_h = m1.slider("σ_h (%)", sig_lo, sig_hi, float(round(sig_pct, 1)), 0.1)
        h_band = m2.slider("Demi-largeur de bande h", 0.0, 0.15, 0.0, 0.005)
        try:
            D_man = HG.band_strategy(S_test, hedge_c, market, sig_h / 100, h_band)
            strategies["Réglage manuel"] = (hedge_pnl(S_test, D_man, hedge_c, market), fees_paid(S_test, D_man, hedge_c, market),
                                            f"σ_h = {sig_h:.1f} %, h = {h_band:.3f}")
        except ArbitrageError as e:
            st.error(str(e))

        h3("OPTIMISATION DES RÉGLAGES")
        o1, o2, o3 = st.columns(3)
        meth_opt = o1.radio("Optimiseur", ["Bayésien", "PSO", "Les deux"], horizontal=True)
        budget = o2.slider("Évaluations par méthode", 24, 80, 40, 8)
        o3.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        bounds = (np.array([sig_lo / 100, 0.0]), np.array([sig_hi / 100, 0.15]))
        if o3.button("Lancer l'optimisation", type="primary"):
            for name in (["Bayésien", "PSO"] if meth_opt == "Les deux" else [meth_opt]):
                bar = st.progress(0.0, text=f"{name} en cours")
                f = HG.Objective(S_opt, hedge_c, market, bounds)
                cb = lambda x, b=bar, n=name: b.progress(min(x, 1.0), text=f"{n} en cours")
                theta = (OPT.bayes_opt if name == "Bayésien" else OPT.pso)(f, budget=budget, callback=cb)[0]
                bar.empty()
                store[name] = {"theta": theta, "curve": f.curve(), "X": np.array(f.X)}
        for name in ("Bayésien", "PSO"):
            if name in store:
                th = store[name]["theta"]; D_o = HG.band_strategy(S_test, hedge_c, market, th[0], th[1])
                strategies[name] = (hedge_pnl(S_test, D_o, hedge_c, market), fees_paid(S_test, D_o, hedge_c, market),
                                    f"σ_h = {th[0] * 100:.1f} %, h = {th[1]:.3f}")
        if any(n in store for n in ("Bayésien", "PSO")):
            fig, axs = plt.subplots(1, 2, figsize=(12, 3.3))
            for name, col in (("Bayésien", GOLD), ("PSO", VIOLET)):
                if name in store:
                    cv, X = store[name]["curve"], store[name]["X"]
                    axs[0].plot(np.arange(1, len(cv) + 1), cv, color=col, lw=1.6, label=name)
                    axs[1].scatter(X[:, 0] * 100, X[:, 1], s=14, color=col, alpha=0.75, label=name, edgecolors="none")
                    axs[1].scatter([store[name]["theta"][0] * 100], [store[name]["theta"][1]], s=90, marker="x", color=col, linewidths=2)
            axs[1].scatter([sig_pct], [0], s=70, marker="s", facecolor="none", edgecolor=TEXT, label="delta CRR")
            axs[0].set(xlabel="évaluations", ylabel="meilleure CVaR (échantillon d'optimisation)", title="convergence")
            axs[1].set(xlabel="σ_h (%)", ylabel="h", title="points évalués")
            axs[0].legend(); axs[1].legend(); fig.tight_layout(); show(fig)

        h3("DEEP HEDGING")
        note("Un réseau de neurones place chaque semaine une bande autour du delta CRR à partir du temps écoulé, du cours, du delta "
             "et de la volatilité récente. Il est entraîné à minimiser directement la CVaR, frais compris.")
        pretrained = ROOT / "results" / "models" / "deep_hedging_heston.npz"
        ref_c = Contract()
        is_default = (all(abs(getattr(hedge_c, f) - getattr(ref_c, f)) < 1e-5 for f in ("S0", "K", "T", "r", "sigma", "q"))
                      and hedge_c.kind == ref_c.kind and market == Market())
        d1, d2, d3 = st.columns(3)
        iters = d1.select_slider("Itérations d'entraînement", options=[200, 400, 600, 1000, 1500], value=400)
        M_train = d2.select_slider("Trajectoires d'entraînement", options=[4000, 8000, 16000], value=8000)
        d3.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        if is_default and pretrained.exists() and "Deep hedging" not in store:
            store["Deep hedging"] = {"net": DH.BandNet.load(pretrained), "hist": None, "label": "pré-entraîné (1 500 itérations)"}
        if d3.button("Entraîner le réseau", type="primary"):
            S_train = cached_paths(hedge_c, market, int(M_train), 11)
            bar = st.progress(0.0, text="Entraînement")
            net, hist = DH.train(S_train, hedge_c, market, iters=int(iters), batch=1000,
                                 callback=lambda x: bar.progress(min(x, 1.0), text="Entraînement"))
            bar.empty()
            store["Deep hedging"] = {"net": net, "hist": hist, "label": f"{iters} itérations"}
        if "Deep hedging" in store:
            net = store["Deep hedging"]["net"]
            p_dh, D_dh = DH.evaluate(net, S_test, hedge_c, market)
            strategies["Deep hedging"] = (p_dh, fees_paid(S_test, D_dh, hedge_c, market), store["Deep hedging"]["label"])
            fig, axs = plt.subplots(1, 2, figsize=(12, 3.2))
            hist = store["Deep hedging"]["hist"]
            if hist is not None:
                axs[0].plot(hist, color=LINE, lw=0.6)
                axs[0].plot(pd.Series(hist).rolling(25, min_periods=1).mean(), color=VIOLET, lw=1.6)
                axs[0].set(xlabel="itération", ylabel="CVaR du lot", title="apprentissage")
            else:
                axs[0].axis("off"); axs[0].text(0.02, 0.5, "Modèle pré-entraîné chargé\n(results/models/deep_hedging_heston.npz)", color=MUTED)
            wk = market.N // 2; Sg = np.linspace(hedge_c.S0 * 0.6, hedge_c.S0 * 1.5, 150)
            Dg = HG.crr_deltas(np.repeat(Sg[:, None], market.N + 1, 1), hedge_c, market)[:, wk]
            Xg = np.stack([np.full_like(Sg, wk / market.N), np.log(Sg / hedge_c.K) / 0.3, Dg, np.zeros_like(Sg)], -1)[None]
            Lg, Ug = net.bands(Xg, Dg[None])
            axs[1].fill_between(Sg, Lg[0], Ug[0], color=VIOLET, alpha=0.4, lw=0, label="bande apprise")
            axs[1].plot(Sg, Dg, color=TEXT, lw=1.2, label="delta CRR")
            axs[1].set(xlabel="cours", ylabel="actions", title=f"bande apprise, date {wk}/{market.N}"); axs[1].legend()
            fig.tight_layout(); show(fig)

        h3("COMPARAISON HORS ÉCHANTILLON")
        base_cvar = cvar(pnl_base); rows = []
        for name, (x, fees, setting) in strategies.items():
            s = risk_stats(x)
            rows.append({"stratégie": name, "réglage": setting, **s, "frais payés": fees, "gain de CVaR": 1 - s["CVaR 95 %"] / base_cvar})
        comp = pd.DataFrame(rows)
        best = comp.loc[comp["CVaR 95 %"].idxmin()]
        a, b, c_ = st.columns(3)
        kpi(a, "CVaR · delta CRR", fmt(base_cvar, 2), f"prime encaissée {fmt(price(hedge_c, market.N), 4)}")
        kpi(b, "Meilleure stratégie", best["stratégie"], best["réglage"])
        kpi(c_, "Gain de CVaR", f"{best['gain de CVaR'] * 100:+.1f} %".replace(".", ","), f"CVaR {fmt(best['CVaR 95 %'], 2)}")
        table(comp, 4)
        palette = {"Delta CRR": RED, "Leland": MUTED, "Réglage manuel": BLUE, "Bayésien": GOLD, "PSO": VIOLET, "Deep hedging": GREEN}
        fig, axs = plt.subplots(1, 2, figsize=(12, 3.5), gridspec_kw={"width_ratios": [1.7, 1]})
        lo = np.quantile(pnl_base, 0.005); hi = np.quantile(pnl_base, 0.995)
        for name, (x, _, _) in strategies.items():
            axs[0].hist(x, bins=np.linspace(lo, hi, 120), histtype="step", lw=1.3, color=palette.get(name, BLUE), density=True, label=name)
            axs[0].axvline(-cvar(x), color=palette.get(name, BLUE), lw=0.8, ls=":")
        axs[0].axvline(0, color=MUTED, lw=0.7); axs[0].set(xlabel="P&L du vendeur", title="distribution (pointillés : −CVaR)"); axs[0].legend()
        axs[1].barh(comp["stratégie"], comp["CVaR 95 %"], color=[palette.get(n, BLUE) for n in comp["stratégie"]], height=0.55)
        for yy, v in enumerate(comp["CVaR 95 %"]):
            axs[1].text(v, yy, f" {v:.2f}", va="center", fontsize=8, color=TEXT)
        axs[1].invert_yaxis(); axs[1].set(title="CVaR 95 % (plus bas = mieux)"); axs[1].grid(axis="y", visible=False)
        axs[1].set_xlim(0, comp["CVaR 95 %"].max() * 1.18)
        fig.tight_layout(); show(fig)


# =============================================================================
# 6. Volatilité GARCH
# =============================================================================
@st.cache_data(show_spinner=False)
def cached_garch(prices: pd.Series) -> dict:
    return G.compare(prices)


with tabs[5]:
    note("Estimation de la volatilité d'un sous-jacent à partir de son historique. Le GJR-GARCH ajoute l'effet de levier "
         "(une baisse fait plus monter la volatilité qu'une hausse) ; un test du rapport de vraisemblance choisit le modèle.")
    up = st.file_uploader("Historique de cours (CSV : colonnes date et close)", type=["csv", "txt"])
    prices, source = None, ""
    if up is not None:
        try:
            prices, source = G.read_prices_csv(up), up.name
        except Exception as e:
            st.error(f"Lecture impossible : {e}")
    if prices is None:
        prices, source = G.simulate_prices(), "série simulée"
        note("Aucun fichier chargé : série GJR-GARCH simulée (data/sample_prices.csv) pour la démonstration.")
    res = cached_garch(prices)
    fc, sig_g = G.forecast(res["best"], res["r_pct"], contract.T)
    sig_hist = float(res["r_pct"].std() * np.sqrt(252) / 100)
    a, b, c_, d_ = st.columns(4)
    kpi(a, "Source", source if len(source) < 28 else source[:25] + "...", f"{len(res['r_pct'])} rendements")
    kpi(b, "Volatilité historique", f"{fmt(sig_hist * 100, 2)} %", "écart-type × √252")
    kpi(c_, f"σ prévu sur {fmt(contract.T, 2)} an", f"{fmt(sig_g * 100, 2)} %", res["best_name"])
    verdict = "asymétrie significative" if res["p_value"] < 0.05 else "pas d'asymétrie significative"
    kpi(d_, "Test GARCH vs GJR", f"LR = {fmt(res['LR'], 1)}", f"p = {res['p_value']:.1e} · {verdict}")
    st.button(f"Utiliser σ = {fmt(sig_g * 100, 2)} % dans la plateforme", on_click=set_sigma, args=(sig_g * 100,), type="primary", key="use_garch")
    keys = ["mu", "omega", "alpha", "gamma", "beta", "persistance", "vol long terme", "demi-vie (jours)", "log-vraisemblance", "AIC", "BIC"]
    params = pd.DataFrame({"paramètre": keys, "GARCH(1,1)": [res["garch"][k] for k in keys], "GJR-GARCH": [res["gjr"][k] for k in keys]})
    _, s2_g = G.variance_filter(res["garch"]["params"], res["r_pct"]); _, s2_j = G.variance_filter(res["gjr"]["params"], res["r_pct"])
    dates = prices.index[1:]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.3), gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
    axs[0].plot(dates, res["r_pct"], color=MUTED, lw=0.35); axs[0].set(title="rendements quotidiens (%)")
    axs[1].plot(dates, np.sqrt(s2_g * 252) / 100, color=BLUE, lw=0.6, label="GARCH(1,1)")
    axs[1].plot(dates, np.sqrt(s2_j * 252) / 100, color=GOLD, lw=0.8, label="GJR-GARCH")
    axs[1].axhline(sig_hist, color=MUTED, lw=0.8, ls=":", label="historique"); axs[1].set(title="volatilité conditionnelle annualisée")
    axs[1].legend()
    eg = np.linspace(-5, 5, 201); s2bar = res["r_pct"].var()
    for fit_, col, lab in ((res["garch"], BLUE, "GARCH(1,1)"), (res["gjr"], GOLD, "GJR-GARCH")):
        axs[2].plot(eg, fit_["omega"] + (fit_["alpha"] + fit_["gamma"] * (eg < 0)) * eg ** 2 + fit_["beta"] * s2bar, color=col, lw=1.4, label=lab)
    axs[2].set(title="impact d'un choc sur la variance", xlabel="choc de la veille (%)"); axs[2].legend()
    for ax in axs[:2]:
        for lbl in ax.get_xticklabels():
            lbl.set_fontsize(7)
    fig.tight_layout(); show(fig)
    left, right = st.columns([1.2, 1])
    with left:
        fig, ax = plt.subplots(figsize=(6.4, 3))
        ax.plot(np.arange(1, len(fc) + 1), np.sqrt(fc * 252) / 100, color=GOLD, lw=1.4, label="volatilité prévue")
        ax.axhline(sig_g, color=GOLD, lw=0.9, ls="--", label=f"moyenne = σ CRR {sig_g:.2%}")
        ax.axhline(sig_hist, color=MUTED, lw=0.9, ls=":", label=f"historique {sig_hist:.2%}")
        ax.set(xlabel="jours", title="structure par terme de la volatilité prévue"); ax.legend()
        show(fig)
    with right:
        table(params, 5)
