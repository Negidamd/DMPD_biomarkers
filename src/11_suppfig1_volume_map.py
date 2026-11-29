"""Supplementary Figure 1: CAT12 regional gray matter volume and DM-PD across disease years 1-10.

Every region is coloured by -ln(OR) per SD from the overall GEE model (M1): the 58 neuromorphometrics structures
of the secondary family and Ch4 (Julich-Brain labels 25 and 26, primary family), which replaces the broader
neuromorphometrics basal forebrain label. Red = smaller volume in DM-PD; black outline = q < 0.05.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from nilearn import datasets, image, plotting

from common import config, FIG_DIR, TAB_DIR

NM, JU = config.ATLAS_DIR / "cat12_neuromorphometrics", config.ATLAS_DIR / "julichbrain.nii"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "font.weight": "normal", "pdf.fonttype": 42})

p = pd.read_csv(TAB_DIR / "byyear_primary.csv")
s = pd.read_csv(TAB_DIR / "byyear_secondary.csv")
cat = pd.concat([s, p[p["var"] == "CAT_Ch4"]])
cat = cat[cat.test == "overall"]
assert len(cat) == 59

tmpl = datasets.load_mni152_template(resolution=1)
nm_img = nib.load(str(NM / "neuromorphometrics.nii.gz"))
nm = np.asarray(nm_img.dataobj).astype(int)
tab = pd.read_csv(NM / "neuromorphometrics.csv", sep=";")
pair = {}
for _, r in tab.iterrows():
    if r.ROIname.startswith(("Left ", "Right ")):
        pair.setdefault(r.ROIname.split(" ", 1)[1], []).append(int(r.ROIid))
ju_img = image.resample_to_img(nib.load(str(JU)), nm_img, interpolation="nearest")
ch4 = np.isin(np.asarray(ju_img.dataobj).astype(int), [25, 26])
xyz = nib.affines.apply_affine(nm_img.affine, np.argwhere(ch4))

val = np.zeros(nm.shape, np.float32)
sig = np.zeros(nm.shape, np.float32)
for _, r in cat.iterrows():
    m = ch4 if r["var"] == "CAT_Ch4" else (np.isin(nm, pair[r["var"].replace("CAT_GM_", "")]) & ~ch4)
    val[m] = -np.log(r.OR)
    if r.q < 0.05:
        sig[m] = 1
val_img, sig_img = nib.Nifti1Image(val, nm_img.affine), nib.Nifti1Image(sig, nm_img.affine)

VMAX = float(np.ceil(np.abs(np.log(cat.OR)).max() * 10) / 10)
CMAP = LinearSegmentedColormap.from_list("risk_div", ["#3F5FB8", "#AFC0E8", "#F7F7F7", "#F4AFAC", "#E8423F"])
SL = [("z", -26), ("z", -12), ("z", 4), ("z", 24), ("z", 46), ("y", round(float(xyz[:, 1].mean())))]
W, lab_w = 7.2, 0.55
cw = (W - lab_w) / len(SL)
ch = 1.25
H = 0.25 + ch + 0.75
fig = plt.figure(figsize=(W, H))
y0 = H - 0.25 - ch
for j, (mode, c) in enumerate(SL):
    ax = fig.add_axes([(lab_w + j * cw) / W, y0 / H, cw / W, ch / H])
    d = plotting.plot_anat(tmpl, display_mode=mode, cut_coords=[c], axes=ax, figure=fig, annotate=False,
                           draw_cross=False, black_bg=False, dim=0, colorbar=False, threshold=1e-3)
    d.add_overlay(val_img, cmap=CMAP, vmin=-VMAX, vmax=VMAX, threshold=1e-6)
    if sig.any():
        d.add_contours(sig_img, levels=[0.5], colors="black", linewidths=0.7)
    label = f"{'Axial z' if mode == 'z' else 'Coronal y'} = {c}".replace("-", "−")
    fig.text((lab_w + (j + 0.5) * cw) / W, (H - 0.22) / H, label, ha="center", va="bottom", fontsize=7.5)
r0 = cat.iloc[0]
fig.text(0.2 / W, (y0 + ch / 2) / H, "Disease years 1–10", rotation=90, ha="center", va="center", fontsize=8.5,
         fontweight="bold")
fig.text(0.42 / W, (y0 + ch / 2) / H, f"n = {int(r0.n_part)} ({int(r0.n_dm_part)} DM-PD)", rotation=90,
         ha="center", va="center", fontsize=7)
cax = fig.add_axes([(lab_w + 1.2 * cw) / W, 0.3 / H, 3.6 * cw / W, 0.08 / H])
cb = fig.colorbar(ScalarMappable(norm=Normalize(-VMAX, VMAX), cmap=CMAP), cax=cax, orientation="horizontal")
ticks = np.round(np.linspace(-VMAX, VMAX, 5), 2)
cb.set_ticks(ticks)
cb.set_ticklabels([f"{np.exp(-t):.2f}" for t in ticks])
cb.ax.tick_params(labelsize=7, length=2)
cb.set_label("Odds ratio for DM-PD per SD of regional volume (red = smaller in DM-PD); black outline = FDR q < 0.05",
             fontsize=7.5)
for ext in ("png", "pdf"):
    fig.savefig(FIG_DIR / f"suppfig1_regional_volume.{ext}", dpi=245, bbox_inches="tight", pad_inches=0.03,
                facecolor="white")
print(f"{int((cat.q < 0.05).sum())} of 59 regions with q < 0.05; OR {cat.OR.min():.2f}-{cat.OR.max():.2f}; scale ±{VMAX}")
