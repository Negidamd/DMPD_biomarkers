"""Figure 2: (A) overall GEE odds ratio (M1) with 95% CI and q; (B) year-specific odds ratios by disease year.

Rows: every primary marker with q < 0.05 in M1 or M2, plus striatal DaT, total gray matter, Ch4 and SAA status,
grouped by system. In (B), years with fewer than 20 DM-PD or 20 non-DM-PD are blank and "n.e." marks a model
that could not be estimated (complete separation). The colour gradient is oriented so that red is the worse
direction: -ln(OR) where lower values are worse, +ln(OR) for SAA status.
"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

import plot_style as st
from common import FIG_DIR, TAB_DIR

st.apply()
prim = pd.read_csv(TAB_DIR / "byyear_primary.csv")
yr = pd.read_csv(TAB_DIR / "byyear_yearly.csv")
ov = prim[prim.test == "overall"].set_index("var")
sig = prim.loc[prim.q < 0.05, "var"].unique().tolist()
fixed = ["DAT_STRIATUM_REF_CWM", "CAT_GM_total", "CAT_Ch4", "SAA_CSF_POS"]
SYSTEM = {"DaT SBR": 0, "CAT12 total volume": 1, "CAT12 regional volume": 1, "Cortical thickness": 2,
          "SAA status": 3, "SAA kinetics": 3}
SYSNAME = ["DaT binding", "Gray matter volume", "Cortical thickness", "CSF α-synuclein SAA"]
FIRST = {"CAT_GM_total": 0}                        # total gray matter before Ch4
rows = sorted(set(sig) | set(fixed), key=lambda v: (SYSTEM[ov.loc[v, "family"]], FIRST.get(v, 1), ov.loc[v, "p"]))
NAMES = {"DAT_STRIATUM_REF_CWM": "Striatum", "DAT_CAUDATE_REF_CWM": "Caudate", "DAT_PUTAMEN_REF_CWM": "Putamen",
         "CAT_GM_total": "Total", "CAT_Ch4": "Ch4", "SAA_CSF_POS": "SAA positive"}
TH = {"lateralorbitofrontal": "Lateral orbitofrontal", "inferiortemporal": "Inferior temporal",
      "superiortemporal": "Superior temporal", "middletemporal": "Middle temporal"}
HIGH_IS_WORSE = {"SAA_CSF_POS"}


def region_name(lab):
    # neuromorphometrics labels start with an abbreviation: "Calc calcarine cortex" -> "Calcarine cortex"
    if lab.startswith("MSFG"):
        return "Medial superior frontal"
    return re.sub(r"^[A-Z][A-Za-z]*\s+(?=[a-z])", "", lab).capitalize()


def name(v):
    if v not in NAMES and ov.loc[v, "family"] == "CAT12 regional volume":
        return region_name(ov.loc[v, "marker"])
    return NAMES.get(v) or TH.get(ov.loc[v, "marker"], ov.loc[v, "marker"].capitalize())


# y layout: a header line for each system, then its markers
ypos, headers, y = {}, [], 0.0
for g in range(4):
    members = [v for v in rows if SYSTEM[ov.loc[v, "family"]] == g]
    if not members:
        continue
    headers.append((y, SYSNAME[g]))
    y += 1.0
    for v in members:
        ypos[v] = y
        y += 1.0
    y += 0.25
ymax = y - 0.25

W = st.W2
row_h = 0.205
top, bot = 0.62, 0.62
H = top + ymax * row_h + bot
fig = plt.figure(figsize=(W, H))


def axes_in(x0, w):
    return fig.add_axes([x0 / W, bot / H, w / W, (H - top - bot) / H])


X_LAB, W_LAB = 0.05, 1.20
X_FOR, W_FOR = 1.28, 1.30
X_TXT, W_TXT = 2.62, 1.30
X_HM, W_HM = 4.08, 2.55
X_CB = X_HM + W_HM + 0.10
ax_lab, ax_for, ax_txt, ax_hm = axes_in(X_LAB, W_LAB), axes_in(X_FOR, W_FOR), axes_in(X_TXT, W_TXT), axes_in(X_HM, W_HM)
for a in (ax_lab, ax_for, ax_txt, ax_hm):
    a.set_ylim(ymax - 0.5, -0.5)
for a in (ax_lab, ax_txt):
    a.set_xlim(0, 1)
    a.axis("off")

for yy, txt in headers:
    ax_lab.text(0.0, yy, txt, weight="bold", size=7, va="center")
for v, yy in ypos.items():
    ax_lab.text(0.08, yy, name(v), size=6.5, va="center")

# (A) forest
for yy, _ in headers:
    ax_for.axhspan(yy - 0.5, yy + 0.5, color="#F2F2F2", lw=0, zorder=0)
ax_for.axvline(1, color="black", ls=(0, (4, 3)), lw=0.6, zorder=1)
for v, yy in ypos.items():
    o = ov.loc[v]
    d = "ns" if o.q >= 0.05 else ("down" if o.OR < 1 else "up")
    ax_for.plot([o.lo, o.hi], [yy, yy], color="black", lw=0.8, zorder=2)
    ax_for.scatter([o.OR], [yy], s=22, color=st.PT_FILL[d], edgecolor="black", lw=0.4, zorder=3)
    ax_txt.text(0.02, yy, f"{o.OR:.2f} ({o.lo:.2f}–{o.hi:.2f})", size=6.5, va="center")
    ax_txt.text(0.74, yy, st.fmt_p(o.q), size=6.5, va="center", style="italic",
                color=st.SIG if o.q < 0.05 else "black")
ax_for.set_xscale("log")
ax_for.set_xlim(0.38, 1.6)
ax_for.set_xticks([0.5, 0.75, 1, 1.5])
ax_for.set_xticklabels(["0.5", "0.75", "1", "1.5"])
ax_for.minorticks_off()
ax_for.set_yticks([])
ax_for.set_xlabel("Overall OR for DM-PD (per SD)")
ax_txt.text(0.02, -0.95, "OR (95% CI)", size=6.5, weight="bold", va="bottom")
ax_txt.text(0.74, -0.95, "q", size=6.5, weight="bold", style="italic", va="bottom")

# (B) year-specific odds ratios
VMAX = float(np.log(3))
norm = Normalize(-VMAX, VMAX)
years = range(1, 11)
not_estimable = []
for yy, _ in headers:
    ax_hm.axhspan(yy - 0.5, yy + 0.5, color="#F2F2F2", lw=0, zorder=0)
for v, yy in ypos.items():
    g = yr[yr["var"] == v].set_index("year")
    for year in years:
        OR, hi = g.OR.get(year, np.nan), g.hi.get(year, np.nan)
        if not np.isfinite(OR):
            ax_hm.add_patch(plt.Rectangle((year - 0.5, yy - 0.5), 1, 1, facecolor="white", edgecolor="#D0D0D0", lw=0.4))
            continue
        if not np.isfinite(hi) or OR > 50:
            ax_hm.add_patch(plt.Rectangle((year - 0.5, yy - 0.5), 1, 1, facecolor="white", edgecolor="#D0D0D0", lw=0.4))
            ax_hm.text(year, yy, "n.e.", ha="center", va="center", size=5.2, color="#7F7F7F", style="italic")
            not_estimable.append((v, year))
            continue
        w = np.log(OR) if v in HIGH_IS_WORSE else -np.log(OR)
        c = st.RISK_DIV(norm(np.clip(w, -VMAX, VMAX)))
        ax_hm.add_patch(plt.Rectangle((year - 0.5, yy - 0.5), 1, 1, facecolor=c, edgecolor="white", lw=0.6))
        lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
        ax_hm.text(year, yy, f"{OR:.2f}", ha="center", va="center", size=5.2, color="white" if lum < 0.55 else "black")
ax_hm.set_xlim(0.5, 10.5)
ax_hm.set_xticks(list(years))
ax_hm.xaxis.set_ticks_position("top")
ax_hm.xaxis.set_label_position("top")
ax_hm.set_xlabel("Years since diagnosis", labelpad=3)
ax_hm.set_yticks([])
ax_hm.tick_params(axis="x", length=0, pad=2)
for sp in ax_hm.spines.values():
    sp.set_visible(False)

cax = fig.add_axes([X_CB / W, (bot + 0.15) / H, 0.09 / W, (H - top - bot - 0.3) / H])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=st.RISK_DIV), cax=cax)
tk = np.log([3, 2, 1, 0.5, 1 / 3])
cb.set_ticks(-tk)
cb.set_ticklabels(["3", "2", "1", "0.5", "0.33"])
cb.ax.tick_params(labelsize=5.5, length=2, width=0.5)
cb.outline.set_linewidth(0.5)
cb.set_label("Year-specific OR\n(red = worse direction)", size=6)

fig.text(0.02 / W, (H - 0.12) / H, "A", size=12, weight="bold", va="top")
fig.text((X_HM - 0.28) / W, (H - 0.12) / H, "B", size=12, weight="bold", va="top")

# labels and values must not overlap
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for a in (ax_lab, ax_txt):
    bbs = [t.get_window_extent(renderer) for t in a.texts]
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            assert not bbs[i].overlaps(bbs[j]), f"text overlap: {a.texts[i].get_text()} / {a.texts[j].get_text()}"
for ext in ("png", "pdf"):
    fig.savefig(FIG_DIR / f"figure2_odds_ratios_by_year.{ext}", dpi=245, bbox_inches="tight", pad_inches=0.03)
print(f"{len(rows)} markers; not estimable: {not_estimable}")
