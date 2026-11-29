"""Figure 3: cortical thickness and gray matter volume, every region coloured by its association with DM-PD.

Overall GEE odds ratio per SD across disease years 1-10 (byyear_primary.csv). One diverging scale for both panels:
red = thinner or smaller in DM-PD, blue = thicker or larger. Black outline = q < 0.05 (198-test BH correction).
  A  FreeSurfer thickness, 34 Desikan-Killiany regions (bilateral mean), fsaverage inflated surface.
  B  CAT12 volume, 58 neuromorphometrics regions and Ch4 (Julich-Brain labels 25 and 26), MNI152 slices.
"""
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from nilearn import datasets, image, plotting
from PIL import Image

from common import config, FIG_DIR, TAB_DIR

FS = config.ATLAS_DIR / "fsaverage_aparc" / "fsaverage"
NM, JU = config.ATLAS_DIR / "cat12_neuromorphometrics", config.ATLAS_DIR / "julichbrain.nii"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "pdf.fonttype": 42})
t = pd.read_csv(TAB_DIR / "byyear_primary.csv")
t = t[t.test == "overall"]
cth = t[t.family == "Cortical thickness"].set_index("marker")
vol = t[t.family == "CAT12 regional volume"]
assert len(cth) == 34 and len(vol) == 59, (len(cth), len(vol))

VMAX = float(np.ceil(np.abs(np.log(pd.concat([cth.OR, vol.OR]))).max() * 10) / 10)
CMAP = LinearSegmentedColormap.from_list("stm_div", ["#3F5FB8", "#AFC0E8", "#F7F7F7", "#F4AFAC", "#E8423F"])
NORM = Normalize(-VMAX, VMAX)
print(f"thickness OR {cth.OR.min():.2f}-{cth.OR.max():.2f}, q<0.05: {int((cth.q < 0.05).sum())}; "
    f"volume OR {vol.OR.min():.2f}-{vol.OR.max():.2f}, q<0.05: {int((vol.q < 0.05).sum())}; scale ±{VMAX} (-ln OR)")

VIEWS = [("lh", "lateral"), ("lh", "medial"), ("rh", "medial"), ("rh", "lateral")]
VIEW_LABEL = {("lh", "lateral"): "Left lateral", ("lh", "medial"): "Left medial",
              ("rh", "medial"): "Right medial", ("rh", "lateral"): "Right lateral"}
tmp = Path(tempfile.mkdtemp())


def crop(path):
    a = np.asarray(Image.open(path).convert("RGB"))
    nz = np.where((a < 248).any(axis=2))
    return a[nz[0].min():nz[0].max() + 1, nz[1].min():nz[1].max() + 1]


surf_imgs = []
for h, view in VIEWS:
    lab, _, names = nib.freesurfer.read_annot(str(FS / "label" / f"{h}.aparc.annot"))
    names = [n.decode() for n in names]
    assert not set(cth.index) - set(names), set(cth.index) - set(names)
    geo = nib.freesurfer.read_geometry(str(FS / "surf" / f"{h}.inflated"))
    s = nib.freesurfer.read_morph_data(str(FS / "surf" / f"{h}.sulc"))
    bg = 0.27 + 0.11 * np.clip(s / (2 * s.std()), -1, 1)
    val, sig = np.zeros(len(lab)), np.zeros(len(lab), int)
    for reg, r in cth.iterrows():
        k = lab == names.index(reg)
        val[k] = -np.log(r.OR)
        sig[k] = int(r.q < 0.05)
    fig = plt.figure(figsize=(3.2, 2.6))
    ax = fig.add_subplot(111, projection="3d")
    plotting.plot_surf_stat_map(geo, val, bg_map=bg, hemi="left" if h == "lh" else "right", view=view,
                                engine="matplotlib", cmap=CMAP, colorbar=False, threshold=1e-6, vmin=-VMAX, vmax=VMAX,
                                symmetric_cbar=True, axes=ax, figure=fig)
    if sig.any():
        plotting.plot_surf_contours(geo, sig, levels=[1], colors=["black"], axes=ax, figure=fig)
    f = tmp / f"{h}_{view}.png"
    fig.savefig(f, dpi=450, facecolor="white")
    plt.close(fig)
    surf_imgs.append(crop(f))

# Panel B: regional volume on slices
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
v_arr, s_arr = np.zeros(nm.shape, np.float32), np.zeros(nm.shape, np.float32)
for _, r in vol.iterrows():
    m = ch4 if r["var"] == "CAT_Ch4" else (np.isin(nm, pair[r["var"].replace("CAT_GM_", "")]) & ~ch4)
    v_arr[m] = -np.log(r.OR)
    s_arr[m] = float(r.q < 0.05)
v_img, s_img = nib.Nifti1Image(v_arr, nm_img.affine), nib.Nifti1Image(s_arr, nm_img.affine)
ch4_y = round(float(nib.affines.apply_affine(nm_img.affine, np.argwhere(ch4))[:, 1].mean()))
SL = [("z", -26), ("z", -12), ("z", 4), ("z", 24), ("z", 46), ("y", ch4_y)]

W, lab_w = 7.2, 0.15
sw = (W - lab_w) / 4
sh = sw * np.mean([a.shape[0] / a.shape[1] for a in surf_imgs])
cw, ch = (W - lab_w) / len(SL), 1.25
H = 0.3 + 0.18 + sh + 0.35 + 0.18 + ch + 0.75
fig = plt.figure(figsize=(W, H))
y = H - 0.3
fig.text(0.02 / W, y / H, "A", fontsize=12, fontweight="bold", va="bottom")
fig.text(0.3 / W, y / H, "Cortical thickness (FreeSurfer, 34 regions)", fontsize=9, fontweight="bold", va="bottom")
y -= 0.18 + sh
for j, img in enumerate(surf_imgs):
    ax = fig.add_axes([(lab_w + j * sw) / W, y / H, sw / W, sh / H])
    ax.imshow(img)
    ax.set_axis_off()
    ax.set_title(VIEW_LABEL[VIEWS[j]], fontsize=7.5, pad=2)
y -= 0.35
fig.text(0.02 / W, y / H, "B", fontsize=12, fontweight="bold", va="bottom")
fig.text(0.3 / W, y / H, "Gray matter volume (CAT12, 58 regions and Ch4)", fontsize=9, fontweight="bold", va="bottom")
y -= 0.18 + ch
for j, (mode, c) in enumerate(SL):
    ax = fig.add_axes([(lab_w + j * cw) / W, y / H, cw / W, ch / H])
    d = plotting.plot_anat(tmpl, display_mode=mode, cut_coords=[c], axes=ax, figure=fig, annotate=False,
                           draw_cross=False, black_bg=False, dim=0, colorbar=False, threshold=1e-3)
    d.add_overlay(v_img, cmap=CMAP, vmin=-VMAX, vmax=VMAX, threshold=1e-6)
    d.add_contours(s_img, levels=[0.5], colors="black", linewidths=0.7)
    ax.set_title(f"{'Axial z' if mode == 'z' else 'Coronal y'} = {c}".replace("-", "−"), fontsize=7.5, pad=2)
cax = fig.add_axes([(lab_w + 1.2 * cw) / W, 0.32 / H, 3.6 * cw / W, 0.08 / H])
cb = fig.colorbar(ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, orientation="horizontal")
ticks = np.round(np.linspace(-VMAX, VMAX, 5), 2)
cb.set_ticks(ticks)
cb.set_ticklabels([f"{np.exp(-x):.2f}" for x in ticks])
cb.ax.tick_params(labelsize=7, length=2)
cb.set_label("Odds ratio for DM-PD per SD (red = thinner or smaller in DM-PD); black outline = FDR q < 0.05",
             fontsize=7.5)
for ext in ("png", "pdf"):
    fig.savefig(FIG_DIR / f"figure3_brain_maps.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03,
                facecolor="white")
print("saved figure3_brain_maps.png")
