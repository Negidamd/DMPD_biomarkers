"""Figure 1: subtype transitions from baseline to disease year 5 (A) and disease year 10 (B)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath

from common import FIG_DIR, SUBTYPE_FILE

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "mathtext.bf": "Arial:bold"})
C_SUB = {"DM": "#D55E00", "IM": "#E69F00", "MMP": "#009E73"}
ORDER = ["DM", "IM", "MMP"]


def text_color(c):
    return "white" if np.mean(matplotlib.colors.to_rgb(c)) * 255 < 128 else "black"


def alluvial(ax, src, dst, lab_dst):
    d = pd.DataFrame({"s": src, "t": dst}).dropna()
    n = len(d)
    gap = 0.03 * n
    ct = pd.crosstab(d["s"], d["t"]).reindex(index=ORDER, columns=ORDER, fill_value=0)
    xl, xr, w = 0.0, 1.0, 0.08

    def stacks(counts):                 # DM on top
        pos, y = {}, n + 2 * gap
        for k in ORDER:
            pos[k] = (y - counts[k], y)
            y -= counts[k] + gap
        return pos

    L, R = stacks(ct.sum(axis=1)), stacks(ct.sum(axis=0))
    lcur = {k: L[k][1] for k in ORDER}
    rcur = {k: R[k][1] for k in ORDER}
    for s in ORDER:
        for t in ORDER:
            f = ct.loc[s, t]
            if f == 0:
                continue
            y0l, y1l = lcur[s] - f, lcur[s]
            y0r, y1r = rcur[t] - f, rcur[t]
            lcur[s] -= f
            rcur[t] -= f
            xm = (xl + w + xr) / 2
            verts = [(xl + w, y1l), (xm, y1l), (xm, y1r), (xr, y1r), (xr, y0r), (xm, y0r), (xm, y0l),
                     (xl + w, y0l), (xl + w, y1l)]
            codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
                     MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
            ax.add_patch(PathPatch(MPath(verts, codes), fc=C_SUB[s], ec="none", alpha=0.35))
    for pos, x0 in ((L, xl), (R, xr)):
        for k in ORDER:
            y0, y1 = pos[k]
            ax.add_patch(Rectangle((x0, y0), w, y1 - y0, fc=C_SUB[k], ec="white", lw=0.5))
            if y1 - y0 > 0.035 * n:
                ax.text(x0 + w / 2, (y0 + y1) / 2, f"{int(y1 - y0)}", ha="center", va="center",
                        fontsize=6.5, color=text_color(C_SUB[k]), rotation=90)
    ax.set_xlim(-0.05, 1.13)
    ax.set_ylim(-gap, n + 3 * gap)
    ax.set_xticks([xl + w / 2, xr + w / 2])
    ax.set_xticklabels(["Baseline", lab_dst])
    ax.set_yticks([])
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.text(0.5, 1.0, f"n = {n}", transform=ax.transAxes, ha="center", va="bottom", fontsize=7)


lon = pd.read_csv(SUBTYPE_FILE)
fig, axes = plt.subplots(1, 2, figsize=(5.6, 3.0), constrained_layout=True)
alluvial(axes[0], lon["subtype_bl"].where(lon["dm_y5"].notna()), lon["subtype_y5"], "Year 5\nfrom diagnosis")
alluvial(axes[1], lon["subtype_bl"].where(lon["dm_y10"].notna()), lon["subtype_y10"], "Year 10\nfrom diagnosis")
for ax, letter in zip(axes, "AB"):
    ax.text(-0.05, 1.05, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")
handles = [Rectangle((0, 0), 1, 1, fc=C_SUB[k]) for k in ORDER]
fig.legend(handles, ["Diffuse-malignant", "Intermediate", "Mild motor-predominant"], loc="lower center",
           bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False, fontsize=7)
for ext in ("png", "pdf"):
    fig.savefig(FIG_DIR / f"figure1_subtype_transitions.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
