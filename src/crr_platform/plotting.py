"""Style graphique commun (figures du rapport, du README et des notebooks)."""
import matplotlib.pyplot as plt

COLORS = {"navy": "#1f3b73", "gold": "#c9a227", "red": "#c0392b", "green": "#2e8b57", "violet": "#6c4ab6",
          "gray": "#8a8f98", "grid": "#d9dde3"}
METHOD_COLORS = {"CRR": COLORS["navy"], "JR": COLORS["gold"], "Tian": COLORS["violet"], "LR": COLORS["green"]}


def apply_style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#4a4f57",
        "axes.grid": True, "grid.color": COLORS["grid"], "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 110,
    })
