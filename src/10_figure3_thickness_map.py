"""Figure 3: cortical thickness and DM-PD across disease years 1-10 on the fsaverage inflated surface.

Colour = -ln(OR) per SD from the overall GEE model (M1) of each Desikan-Killiany region (mean of left and right,
drawn on both hemispheres); only regions with q < 0.05 in the primary correction are coloured.
"""
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from nilearn import plotting
from PIL import Image

from common import config, FIG_DIR, TAB_DIR

FS = config.ATLAS_DIR / "fsaverage_aparc" / "fsaverage"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42, "mathtext.fontset": "custom",
                     "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
ramp = LinearSegmentedColormap.from_list("risk", ["#FBE3E2", "#F4AFAC", "#EE7470", "#E8423F", "#A51C1A"])
CMAP = ListedColormap(ramp(np.linspace(0.12, 1.0, 256)))     # skip the near-white start so low values show on gray
CMAP.set_over(ramp(1.0))

t = pd.read_csv(TAB_DIR / "byyear_primary.csv")
t = t[(t.test == "overall") & t["var"].str.startswith("MRI_CTH_")].copy()
assert len(t) == 34
t["show"] = np.where(t["p"].notna() & (t["q"] < 0.05), -np.log(t["OR"]), 0.0)
VALS = {v.replace("MRI_CTH_", ""): s for v, s in zip(t["var"], t["show"])}
assert any(v > 0 for v in VALS.values()), "no region with q < 0.05"
VMAX = float(np.ceil(max(VALS.values()) * 10) / 10)
NORM = Normalize(0, VMAX)
ref = t[t["var"] == "MRI_CTH_fusiform"].iloc[0]
print("coloured: " + ", ".join(f"{k} {v:.2f}" for k, v in VALS.items() if v > 0) + f"; scale 0 to {VMAX}")

lab, annot, surf, sulc = {}, {}, {}, {}
for h in ("lh", "rh"):
    labels, _, names = nib.freesurfer.read_annot(str(FS / "label" / f"{h}.aparc.annot"))
    lab[h], annot[h] = labels, [n.decode() for n in names]
    surf[h] = nib.freesurfer.read_geometry(str(FS / "surf" / f"{h}.inflated"))
    s = nib.freesurfer.read_morph_data(str(FS / "surf" / f"{h}.sulc"))
    sulc[h] = 0.27 + 0.11 * np.clip(s / (2 * s.std()), -1, 1)     # light gray gyri, mid gray sulci
    assert not set(VALS) - set(annot[h])

VIEWS = [("lh", "lateral"), ("lh", "medial"), ("rh", "medial"), ("rh", "lateral")]
VIEW_LABEL = {("lh", "lateral"): "Left lateral", ("lh", "medial"): "Left medial",
              ("rh", "medial"): "Right medial", ("rh", "lateral"): "Right lateral"}


def render(h, view):
    m = np.zeros(len(lab[h]))
    for reg, v in VALS.items():
        m[lab[h] == annot[h].index(reg)] = min(v, VMAX * 1.5)
    fig = plt.figure(figsize=(3.2, 2.6))
    ax = fig.add_subplot(111, projection="3d")
    plotting.plot_surf_stat_map(surf[h], m, bg_map=sulc[h], hemi="left" if h == "lh" else "right", view=view,
                                engine="matplotlib", cmap=CMAP, colorbar=False, threshold=1e-3, vmin=0, vmax=VMAX,
                                symmetric_cbar=False, axes=ax, figure=fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=450, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    img = np.asarray(Image.open(buf).convert("RGB"))
    nz = np.where((img < 248).any(axis=2))                     # crop to the brain
    r0, r1, c0, c1 = nz[0].min(), nz[0].max() + 1, nz[1].min(), nz[1].max() + 1
    return img[r0 - 4:r1 + 4, c0 - 4:c1 + 4]


imgs = [render(h, v) for h, v in VIEWS]
H0, W0 = imgs[0].shape[:2]
lab_w, W = 0.50, 5.88
cell_w = (W - lab_w) / 4
cell_h = cell_w * H0 / W0
top, cbar_h = 0.16, 0.62
Htot = top + cell_h + cbar_h
fig = plt.figure(figsize=(W, Htot))
y0 = Htot - top - cell_h
for j, img in enumerate(imgs):
    ax = fig.add_axes([(lab_w + j * cell_w) / W, y0 / Htot, cell_w / W, cell_h / Htot])
    ax.imshow(img, interpolation="lanczos")
    ax.set_axis_off()
    ax.text(0.5, 1.02, VIEW_LABEL[VIEWS[j]], transform=ax.transAxes, ha="center", va="bottom", fontsize=7)
x, yc = lab_w * 0.5 / W, (y0 + cell_h / 2) / Htot
fig.text(x - 0.026, yc, "Years 1–10", rotation=90, ha="center", va="center", fontsize=7, fontweight="bold")
fig.text(x - 0.007, yc, "after diagnosis", rotation=90, ha="center", va="center", fontsize=6.5)
fig.text(x + 0.013, yc, f"n = {int(ref.n_part)} ({int(ref.n_dm_part)} DM-PD)", rotation=90, ha="center",
         va="center", fontsize=6.5)

cax = fig.add_axes([(lab_w + cell_w) / W, 0.2 / Htot, 2 * cell_w / W, 0.07 / Htot])
cb = fig.colorbar(ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, orientation="horizontal")
ticks = np.round(np.arange(0, VMAX + 1e-9, 0.2), 2)
cb.set_ticks(ticks)
cb.ax.tick_params(labelsize=6.5, length=2, pad=1.5)
cb.outline.set_linewidth(0.5)
cb.set_label("Per SD of cortical thickness; higher −ln(OR) = thinner cortex in DM-PD", fontsize=7, labelpad=2)
top_ax = cb.ax.twiny()                                         # same positions, labelled as odds ratios
top_ax.set_xlim(cb.ax.get_xlim())
top_ax.set_xticks(ticks)
top_ax.set_xticklabels([f"{np.exp(-t):.2f}" for t in ticks])
top_ax.tick_params(labelsize=6.5, length=2, pad=1)
for sp in top_ax.spines.values():
    sp.set_visible(False)
top_ax.text(1.06, 1.0, "OR", transform=cb.ax.transAxes, ha="left", va="bottom", fontsize=6.5)
cb.ax.text(1.06, 0.0, "−ln(OR)", transform=cb.ax.transAxes, ha="left", va="top", fontsize=6.5)

for ext in ("png", "pdf"):
    fig.savefig(FIG_DIR / f"figure3_cortical_thickness.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03,
                facecolor="white")
w, h = Image.open(FIG_DIR / "figure3_cortical_thickness.png").size
print(f"figure3_cortical_thickness.png: {w} x {h} px")
