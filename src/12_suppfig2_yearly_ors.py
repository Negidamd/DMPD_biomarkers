"""Supplementary Figure 2: year-specific odds ratios with 95% CIs (logistic regression within each disease year,
years with >= 20 DM-PD and >= 20 non-DM-PD); solid line and band = overall GEE OR and 95% CI (M1).

Panels: every primary marker with q < 0.05 in M1 or M2, plus striatal DaT, total gray matter, Ch4 and SAA status.
Colour = direction of the overall association: blue = lower in DM-PD, red = higher, grey = q >= 0.05.
"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_style as st
from common import FIG_DIR, TAB_DIR

st.apply()
prim = pd.read_csv(TAB_DIR / "byyear_primary.csv")
yr = pd.read_csv(TAB_DIR / "byyear_yearly.csv")
ov = prim[prim.test == "overall"].set_index("var")
sig = prim.loc[prim.q < 0.05, "var"].unique().tolist()
fixed = ["DAT_STRIATUM_REF_CWM", "CAT_GM_total", "CAT_Ch4", "SAA_CSF_POS"]
ORDER = {"DaT SBR": 0, "CAT12 total volume": 1, "CAT12 regional volume": 2, "Cortical thickness": 3,
         "SAA status": 4, "SAA kinetics": 5}
SYSTEM = {"DaT SBR": "A", "CAT12 total volume": "B", "CAT12 regional volume": "B", "Cortical thickness": "C",
          "SAA status": "D", "SAA kinetics": "D"}
SYSNAME = {"A": "DaT binding", "B": "Gray matter volume", "C": "Cortical thickness", "D": "CSF α-synuclein SAA"}
panels = sorted(set(sig) | set(fixed), key=lambda v: (ORDER[ov.loc[v, "family"]], ov.loc[v, "p"]))
NAMES = {"DAT_STRIATUM_REF_CWM": "Striatum", "DAT_CAUDATE_REF_CWM": "Caudate", "DAT_PUTAMEN_REF_CWM": "Putamen",
         "CAT_GM_total": "Total", "CAT_Ch4": "Ch4", "SAA_CSF_POS": "SAA positive", "SAA_KIN_T50": "SAA T50"}
TH = {"lateralorbitofrontal": "Lateral orbitofrontal", "inferiortemporal": "Inferior temporal",
      "superiortemporal": "Superior temporal", "middletemporal": "Middle temporal"}
BAND = {"down": "#DCE4F6", "up": "#FBDAD8", "ns": "#EDEDED"}
LINE = {"down": st.DOWN, "up": st.UP, "ns": "#8C8C8C"}


def region_name(lab):
    # neuromorphometrics labels start with an abbreviation: "Calc calcarine cortex" -> "Calcarine cortex"
    if lab.startswith("MSFG"):
        return "Medial superior frontal"
    return re.sub(r"^[A-Z][A-Za-z]*\s+(?=[a-z])", "", lab).capitalize()


def name(v):
    if v in NAMES:
        return NAMES[v]
    lab = ov.loc[v, "marker"]
    if ov.loc[v, "family"] == "CAT12 regional volume":
        return region_name(lab)
    return TH.get(lab, lab.capitalize())


ncol = 5
nrow = int(np.ceil(len(panels) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(st.W2, 1.78 * nrow), sharex=True, sharey=True,
                         gridspec_kw=dict(hspace=0.78, wspace=0.12))
axes = axes.ravel()
seen = set()
for k, (ax, v) in enumerate(zip(axes, panels)):
    o = ov.loc[v]
    q = o.q
    d = "ns" if q >= 0.05 else ("down" if o.OR < 1 else "up")
    ax.axhspan(o.lo, o.hi, color=BAND[d], lw=0, zorder=0)
    ax.axhline(o.OR, color=LINE[d], lw=1.0, zorder=1)
    ax.axhline(1, color="black", ls=(0, (5, 3)), lw=0.6, zorder=1)
    g = yr[(yr["var"] == v) & yr["OR"].notna()]
    ne = g[~np.isfinite(g.hi) | (g.OR > 50)]          # complete separation: not estimable, not drawn
    g = g.drop(ne.index)
    for year in ne.year:
        ax.text(year, 2.6, "n.e.", ha="center", va="center", size=5.5, style="italic", color="#7F7F7F")
    ax.errorbar(g.year, g.OR, yerr=[g.OR - g.lo, g.hi - g.OR], fmt="none", ecolor="black",
                elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=2)
    ax.scatter(g.year, g.OR, s=14, color=st.PT_FILL[d], edgecolor="black", lw=0.4, zorder=3)
    ax.set_title(name(v))
    ax.text(0.04, 0.14, f"OR {o.OR:.2f} ({o.lo:.2f}–{o.hi:.2f})", transform=ax.transAxes, size=6)
    ax.text(0.04, 0.035, f"q={st.fmt_p(q)}", transform=ax.transAxes, size=6, style="italic",
            color=st.SIG if q < 0.05 else "black")
    ax.set_yscale("log")
    ax.set_ylim(0.07, 3.5)
    ax.set_yticks([0.25, 0.5, 1, 2])
    ax.set_yticklabels(["0.25", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_xticks(range(1, 11))
    ax.set_xticklabels([str(i) if i % 2 == 1 else "" for i in range(1, 11)])
    ax.set_xlim(0.4, 10.6)
    letter = SYSTEM[o.family]
    if letter not in seen:
        x0 = -0.30 if k % ncol == 0 else -0.10
        ax.text(x0, 1.17, letter, transform=ax.transAxes, size=12, weight="bold", ha="left", va="bottom")
        ax.text(x0 + (0.17 if k % ncol == 0 else 0.15), 1.185, SYSNAME[letter], transform=ax.transAxes,
                size=7.5, weight="bold", ha="left", va="bottom")
        seen.add(letter)
for ax in axes[len(panels):]:
    ax.axis("off")
for ax in axes[::ncol]:
    ax.set_ylabel("OR for DM-PD (per SD)")
for i, ax in enumerate(axes[:len(panels)]):
    if i + ncol >= len(panels):                       # no panel below: show the year axis here
        ax.tick_params(labelbottom=True)
        ax.set_xlabel("Years since diagnosis")

# the OR and q text must not cover any plotted point or interval
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
clash = []
for ax in axes[:len(panels)]:
    boxes = [t.get_window_extent(renderer) for t in ax.texts if t.get_position()[1] < 0.5]
    for coll in ax.collections + ax.lines:
        segs = getattr(coll, "get_segments", lambda: [])()
        pts = [ax.transData.transform(p) for sgm in segs for p in sgm]
        if hasattr(coll, "get_offsets") and len(coll.get_offsets()):
            pts += list(ax.transData.transform(coll.get_offsets()))
        for b in boxes:
            if any(b.x0 <= x <= b.x1 and b.y0 <= y <= b.y1 for x, y in pts):
                clash.append(ax.get_title())
assert not clash, f"text overlaps data in: {sorted(set(clash))}"
for ext in ("png", "pdf"):
    fig.savefig(FIG_DIR / f"suppfig2_yearly_odds_ratios.{ext}", dpi=290, bbox_inches="tight", pad_inches=0.03)
print(f"{len(panels)} panels")
