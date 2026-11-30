"""crr_platform — pricing par arbres binomiaux, couverture autofinancée et couverture optimisée
sous frictions (Heston, GJR-GARCH, frais), avec optimisation bayésienne et deep hedging."""
from .black_scholes import bs_delta, bs_greeks, bs_price
from .convergence import convergence_table, odd_even_average, richardson
from .lattice import (METHOD_LABELS, METHODS, ArbitrageError, Contract, build_tree, crr_delta, crr_value, greeks,
                      implied_vol, price, tree_params)
from .market import Market, cvar, fees_paid, hedge_pnl, premium, risk_stats, simulate_paths
from .replication import hedge_table, tree_frame

__version__ = "1.0.0"

__all__ = [
    "Contract", "Market", "ArbitrageError", "METHODS", "METHOD_LABELS",
    "price", "greeks", "implied_vol", "build_tree", "tree_params", "crr_value", "crr_delta",
    "bs_price", "bs_delta", "bs_greeks", "convergence_table", "odd_even_average", "richardson",
    "hedge_table", "tree_frame", "simulate_paths", "hedge_pnl", "premium", "fees_paid", "cvar", "risk_stats",
]
