"""Couverture autofinancée dans l'arbre : tableau actions / compte bancaire chemin par chemin."""
from __future__ import annotations

from itertools import product
from math import exp

import numpy as np
import pandas as pd


def tree_frame(tree: dict) -> pd.DataFrame:
    """Arbre à plat : une ligne par nœud."""
    tp = tree["params"]; rows = []
    for i in range(tree["N"] + 1):
        for j in range(i + 1):
            rows.append({"date": i * tp.dt, "hausses": j, "cours": tree["S"][i, j],
                         "valeur option": tree["V"][i, j], "delta": tree["D"][i, j],
                         "compte bancaire": tree["B"][i, j], "exercice anticipé": bool(tree["E"][i, j]) if i < tree["N"] else None})
    return pd.DataFrame(rows)


def hedge_table(tree: dict, max_paths: int = 1024) -> pd.DataFrame:
    """Rejoue la couverture du vendeur sur chacun des 2^N chemins de l'arbre (option européenne).

    Entre deux dates, le compte bancaire est capitalisé au taux sans risque et les dividendes
    sont réinvestis en actions (le nombre d'actions croît de e^{qΔt}). À chaque date, on achète
    ou vend des actions pour atteindre le delta du nœud, en finançant l'opération par le compte.
    La colonne « écart » vérifie que le portefeuille vaut l'option à chaque nœud.
    """
    c = tree["contract"]
    if c.style != "european":
        raise ValueError("Le tableau de réplication est défini pour une option européenne")
    N = tree["N"]
    if 2 ** N > max_paths:
        raise ValueError(f"2^N = {2 ** N} chemins : réduire N")
    S, V, D, B, tp = tree["S"], tree["V"], tree["D"], tree["B"], tree["params"]
    growth = exp(c.q * tp.dt)
    rows = []
    for path in product("HB", repeat=N):
        name, j = "".join(path), 0
        sh, cash = D[0, 0], B[0, 0]
        rows.append({"chemin": name, "date": 0.0, "cours": S[0, 0], "actions avant": 0.0, "cash avant": V[0, 0],
                     "actions échangées": sh, "flux de cash": -sh * S[0, 0], "actions après": sh, "cash après": cash,
                     "portefeuille": sh * S[0, 0] + cash, "valeur option": V[0, 0]})
        for i in range(1, N + 1):
            j += path[i - 1] == "H"
            s = S[i, j]
            sh_b, cash_b = sh * growth, cash * tp.R
            val = sh_b * s + cash_b
            if i < N:
                trade = D[i, j] - sh_b
                cash = cash_b - trade * s
                rows.append({"chemin": name, "date": i * tp.dt, "cours": s, "actions avant": sh_b, "cash avant": cash_b,
                             "actions échangées": trade, "flux de cash": -trade * s, "actions après": D[i, j],
                             "cash après": cash, "portefeuille": D[i, j] * s + cash, "valeur option": V[i, j]})
                sh = D[i, j]
            else:
                due = float(c.payoff(s))
                rows.append({"chemin": name, "date": i * tp.dt, "cours": s, "actions avant": sh_b, "cash avant": cash_b,
                             "actions échangées": np.nan, "flux de cash": np.nan, "actions après": np.nan,
                             "cash après": np.nan, "portefeuille": val, "valeur option": due})
    df = pd.DataFrame(rows)
    df["écart"] = df["portefeuille"] - df["valeur option"]
    return df
