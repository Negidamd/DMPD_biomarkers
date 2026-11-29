"""Figure style shared by the odds ratio figures: Arial, closed frames, direction colours
(blue = lower in DM-PD, red = higher, grey = not significant)."""
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

UP = "#E8423F"
DOWN = "#5677CC"
NS = "#C8C8C8"
SIG = "#D7261E"            # q < 0.05 text
PT_FILL = {"up": UP, "down": DOWN, "ns": NS}
# diverging gradient, oriented so that the red end is the worse direction
RISK_DIV = LinearSegmentedColormap.from_list("risk_div", ["#3F5FB8", "#AFC0E8", "#F7F7F7", "#F4AFAC", "#E8423F"])
W2 = 7.2                   # two-column width, inches


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
        "axes.linewidth": 0.6, "axes.edgecolor": "black", "axes.spines.top": True, "axes.spines.right": True,
        "axes.labelsize": 7, "axes.labelweight": "normal", "axes.titlesize": 8, "axes.titleweight": "normal",
        "axes.titlepad": 3, "axes.grid": False, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": True, "legend.fancybox": False,
        "legend.edgecolor": "black", "legend.fontsize": 5.5, "savefig.dpi": 600, "pdf.fonttype": 42,
        "ps.fonttype": 42, "svg.fonttype": "none",
    })


def fmt_p(p):
    """Two significant figures; E notation below 1E-4."""
    if p >= 1e-4:
        return f"{p:#.2g}"
    m, e = f"{p:.1E}".split("E")
    return f"{m}E{int(e):+03d}".replace("+", "")
