"""Baseline markers from the PPMI tables, each restricted to the baseline window.

DaT SBR          screening or baseline 123I-ioflupane scan within 6 months of enrollment (screening preferred)
FreeSurfer       baseline cortical thickness (34 Desikan-Killiany regions, mean of left and right), total gray
                 matter volume and eTIV; scans with surface holes > Q3 + 3 IQR are excluded
Nigral DTI       FA and MD (mean of eigenvalues) over the six nigral ROIs, scan within 6 months of enrollment
CSF and plasma   baseline values
CSF SAA          baseline status; 150-h kinetic parameters (replicate means) among SAA-positive samples
Genetics         GBA, LRRK2 and SNCA variants, APOE e4, polygenic risk scores

Writes data/baseline_markers.csv and data/marker_dictionary_baseline.csv.
"""
import numpy as np
import pandas as pd

from common import config, BASELINE_FILE, DICTIONARY_FILES, POPULATION_FILE, Logger, raw_path

log = Logger("02_baseline_markers.log")
WINDOW_MONTHS = 6
cohort = pd.read_csv(POPULATION_FILE)
out = cohort[["PATNO"]].copy()
dictionary = []


def add_vars(family, cols, labels, covariates):
    for c, lab in zip(cols, labels):
        dictionary.append({"var": c, "family": family, "label": lab, "covariates": covariates})


enroll = pd.read_csv(config.PPMI_MASTER, usecols=["PATNO", "ENROLL_DATE"], low_memory=False)
enroll = pd.to_datetime(enroll.drop_duplicates("PATNO").set_index("PATNO")["ENROLL_DATE"], format="mixed", errors="coerce")
enroll_month = enroll.dt.year * 12 + enroll.dt.month


def months_from_enroll(patno, date_str):
    d = pd.to_datetime(date_str, format="%m/%Y", errors="coerce")
    return (d.dt.year * 12 + d.dt.month) - patno.map(enroll_month)


def read(name):
    return pd.read_csv(raw_path(name), low_memory=False)


# DaT SBR
x = read("Xing_Core_Lab_-_Quant_SBR")
x = x[x["PATNO"].isin(cohort["PATNO"]) & x["EVENT_ID"].isin(["SC", "BL"]) & (x["DATSCAN_LIGAND"] == "123I-DaTscan")].copy()
x["m_from_enroll"] = months_from_enroll(x["PATNO"], x["DATSCAN_DATE"])
x = x[x["m_from_enroll"].abs() <= WINDOW_MONTHS]
x["r"] = x["EVENT_ID"].map({"SC": 0, "BL": 1})
x = x.sort_values(["PATNO", "r"]).drop_duplicates("PATNO")
dat = {"STRIATUM_REF_CWM": "Striatum", "CAUDATE_REF_CWM": "Caudate", "PUTAMEN_REF_CWM": "Putamen"}
out = out.merge(x[["PATNO"] + list(dat)].rename(columns={c: f"DAT_{c}" for c in dat}), on="PATNO", how="left")
add_vars("DaT SBR", [f"DAT_{c}" for c in dat], list(dat.values()), "age+sex")
log(f"DaT SBR: {out['DAT_STRIATUM_REF_CWM'].notna().sum()}")

# FreeSurfer
aseg = read("FS7_ASEG_VOL")
aseg = aseg[aseg["EVENT_ID"] == "BL"].drop_duplicates("PATNO")
mri = aseg[["PATNO", "EstimatedTotalIntraCranialVol", "TotalGrayVol", "SurfaceHoles"]].rename(
    columns={"EstimatedTotalIntraCranialVol": "MRI_eTIV", "TotalGrayVol": "MRI_VOL_TotalGrayVol",
             "SurfaceHoles": "MRI_SurfaceHoles"})
add_vars("FreeSurfer volume", ["MRI_VOL_TotalGrayVol"], ["Total gray matter"], "age+sex+eTIV+qc")
cth = read("FS7_APARC_CTH")
cth = cth[cth["EVENT_ID"] == "BL"].drop_duplicates("PATNO")
regions = sorted({c[3:] for c in cth.columns if c.startswith("lh_")} & {c[3:] for c in cth.columns if c.startswith("rh_")})
regions = [r for r in regions if r not in ("MeanThickness", "WhiteSurfArea", "unknown")]
thick = cth[["PATNO"]].copy()
for r in regions:
    thick[f"MRI_CTH_{r}"] = (cth[f"lh_{r}"] + cth[f"rh_{r}"]) / 2
mri = mri.merge(thick, on="PATNO", how="outer")
add_vars("Cortical thickness", [f"MRI_CTH_{r}" for r in regions], regions, "age+sex+qc")
out = out.merge(mri, on="PATNO", how="left")
# Surface holes track reconstruction quality and correlate with thinner cortex, so poor reconstructions mimic
# atrophy. Extreme scans are excluded and the models adjust for log(holes).
h = out["MRI_SurfaceHoles"]
q1, q3 = h.quantile(0.25), h.quantile(0.75)
bad = h > q3 + 3 * (q3 - q1)
mri_cols = [c for c in out.columns if c.startswith("MRI_")]
out.loc[bad, mri_cols] = np.nan
log(f"FreeSurfer: {len(regions)} thickness regions; excluded {int(bad.sum())} scans with surface holes > "
    f"{q3 + 3 * (q3 - q1):.0f}; after QC {out['MRI_eTIV'].notna().sum()}")

# Nigral DTI
d = read("DTI_Regions_of_Interest")
d = d[d["PATNO"].isin(cohort["PATNO"])].copy()
d["m_from_enroll"] = months_from_enroll(d["PATNO"], d["INFODT"])
d = d[d["m_from_enroll"].abs() <= WINDOW_MONTHS]
d["val"] = d[[f"ROI{i}" for i in range(1, 7)]].mean(axis=1)
d = d.sort_values(["PATNO", "m_from_enroll"]).drop_duplicates(["PATNO", "Measure"])
wide = d.pivot(index="PATNO", columns="Measure", values="val")
dti = pd.DataFrame({"PATNO": wide.index, "DTI_SN_FA": wide["FA"].values,
                    "DTI_SN_MD": wide[["E1", "E2", "E3"]].mean(axis=1).values})
out = out.merge(dti, on="PATNO", how="left")
add_vars("Nigral DTI", ["DTI_SN_FA", "DTI_SN_MD"], ["Nigral FA", "Nigral MD"], "age+sex")
log(f"Nigral DTI: {out['DTI_SN_FA'].notna().sum()}")

# CSF and plasma
fluid = {"CSF_ABeta42": "CSF Aβ42", "CSF_pTau": "CSF p-tau181", "CSF_tTau": "CSF t-tau",
         "CSF_aSyn": "CSF α-synuclein", "CSF_NfL": "CSF NfL", "CSF_GFAP": "CSF GFAP",
         "Plasma_NfL": "Plasma NfL", "Plasma_GFAP": "Plasma GFAP"}
out = out.merge(cohort[["PATNO"] + list(fluid)], on="PATNO", how="left")
add_vars("CSF and plasma", list(fluid), list(fluid.values()), "age+sex")

# CSF SAA status and kinetics
saa = cohort[["PATNO"]].copy()
saa["SAA_CSF_POS"] = cohort["SAA_Status_Combined"].map({"Positive": 1, "Negative": 0})
out = out.merge(saa, on="PATNO", how="left")
add_vars("SAA status", ["SAA_CSF_POS"], ["CSF SAA positive"], "age+sex")
k = read("SAA_Biospecimen_Analysis_Results")
k = k[k["PATNO"].isin(cohort["PATNO"]) & k["CLINICAL_EVENT"].isin(["BL", "SC"])
      & (k["SAAMethod"] == "Amprion-Alpha-synuclein-SAA") & k["TYPE"].isin(["Cerebrospinal Fluid", "CSF"])].copy()
kin = {"TTT": "Time to threshold (h)", "T50": "T50 (h)", "AUC": "Area under curve",
       "Fmax": "Maximum fluorescence", "SLOPE": "Maximum slope"}
for p in kin:
    k[f"SAA_KIN_{p}"] = k[[f"{p}_150h_Rep{i}" for i in (1, 2, 3)]].mean(axis=1)
k = k[k["SAA_Status"] == "Positive"]          # kinetics are undefined in negative samples
k["r"] = k["CLINICAL_EVENT"].map({"BL": 0, "SC": 1})
k = k.sort_values(["PATNO", "r"]).groupby("PATNO")[[f"SAA_KIN_{p}" for p in kin]].mean().reset_index()
out = out.merge(k, on="PATNO", how="left")
add_vars("SAA kinetics", [f"SAA_KIN_{p}" for p in kin], list(kin.values()), "age+sex")
log(f"CSF SAA status: {out['SAA_CSF_POS'].notna().sum()}; kinetics (SAA-positive): {out['SAA_KIN_T50'].notna().sum()}")

# Genetics
g = cohort[["PATNO", "GBA", "LRRK2", "SNCA", "APOE"]].copy()
for c in ("GBA", "LRRK2", "SNCA"):
    g[f"GEN_{c}"] = np.where(g[c].isna(), np.nan, (g[c].astype(str) != "0").astype(float))
g["GEN_APOE4"] = np.where(g["APOE"].isna(), np.nan, g["APOE"].astype(str).str.contains("E4").astype(float))
out = out.merge(g[["PATNO", "GEN_GBA", "GEN_LRRK2", "GEN_SNCA", "GEN_APOE4"]], on="PATNO", how="left")
prs = read("Polygenic_Risk_Scores")[["PATNO", "META5_excl_LRRK2_GBA_PGS", "GP2_PGS"]]
prs = prs.rename(columns={"META5_excl_LRRK2_GBA_PGS": "GEN_PRS_META5_exGBA_LRRK2", "GP2_PGS": "GEN_PRS_GP2"})
out = out.merge(prs, on="PATNO", how="left")
add_vars("Genetics", ["GEN_GBA", "GEN_LRRK2", "GEN_SNCA", "GEN_APOE4", "GEN_PRS_META5_exGBA_LRRK2"],
         ["GBA variant carrier", "LRRK2 variant carrier", "SNCA A53T carrier", "APOE ε4 carrier",
          "PD polygenic risk score"], "age+sex")
add_vars("Polygenic score (GP2)", ["GEN_PRS_GP2"], ["PRS (GP2 score)"], "age+sex")

assert len(out) == len(cohort) and out["PATNO"].is_unique
out.to_csv(BASELINE_FILE, index=False)
pd.DataFrame(dictionary).to_csv(DICTIONARY_FILES[0], index=False)
log(f"{out.shape[1] - 1} variables for {len(out)} participants")
log.save()
