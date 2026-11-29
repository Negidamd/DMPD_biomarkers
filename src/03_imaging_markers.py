"""Baseline CAT12 gray matter volumes and FLAIR white matter hyperintensities.

CAT12   first T1 session of each participant; its scan date must fall within 6 months of enrollment (month
        resolution, as for DaT). Total gray matter = sum of the neuromorphometrics gray matter ROI volumes;
        regional volumes = left + right of each bilateral gray matter structure; Ch4 = Julich-Brain Ch4 volume.
        Scanner covariates: 3 T vs lower field strength; manufacturer (Siemens reference, GE, Philips, other).
WMH     LST-LPA total lesion volume, log(1 + mL), baseline FLAIR accepted at visual QC, age at the FLAIR visit
        within 0.5 years of baseline age.

Writes data/imaging_markers.csv and data/marker_dictionary_imaging.csv.
"""
import numpy as np
import pandas as pd

from common import config, DICTIONARY_FILES, IMAGING_FILE, POPULATION_FILE, Logger

log = Logger("03_imaging_markers.log")
WINDOW_MONTHS = 6
CAT = config.CAT12_DIR
cohort = pd.read_csv(POPULATION_FILE)
out = cohort[["PATNO"]].copy()
enroll = pd.read_csv(config.PPMI_MASTER, usecols=["PATNO", "ENROLL_DATE"], low_memory=False)
enroll = pd.to_datetime(enroll.drop_duplicates("PATNO").set_index("PATNO")["ENROLL_DATE"], format="mixed", errors="coerce")
enroll_month = enroll.dt.year * 12 + enroll.dt.month
dictionary = []

# CAT12 scans and their dates
man = pd.read_csv(CAT / "PPMI_subject_manifest.csv", low_memory=False)
smap = pd.read_csv(config.T1_SESSION_MAP, sep="\t", low_memory=False)
man["PATNO"] = man["subject"].str.replace("sub-", "", regex=False).astype(int)
man["file_id"] = man["base"]
smap = smap.rename(columns={"SubjectID": "PATNO", "Session": "session"})
man = man.merge(smap[["PATNO", "session", "ScanDate"]], on=["PATNO", "session"], how="left")
dated = man["ScanDate"].isna() & man["session"].str.match(r"^ses-\d{8}$")      # session named by its date
man.loc[dated, "ScanDate"] = pd.to_datetime(man.loc[dated, "session"].str[4:], format="%Y%m%d").dt.strftime("%Y-%m-%d")
man["ScanDate"] = pd.to_datetime(man["ScanDate"], errors="coerce")
man = man[man["PATNO"].isin(cohort["PATNO"])].copy()
man["m_from_enroll"] = (man["ScanDate"].dt.year * 12 + man["ScanDate"].dt.month) - man["PATNO"].map(enroll_month)
keep = man["m_from_enroll"].abs() <= WINDOW_MONTHS
log(f"CAT12 scans in the population: {len(man)}; within {WINDOW_MONTHS} months of enrollment: {int(keep.sum())}")
man = man[keep]

sc = pd.read_csv(CAT / "PPMI_scanner_site.csv", low_memory=False)
sc["scan_3T"] = (sc["field_strength_T"] >= 3).astype(float)
mf = sc["Manufacturer"].fillna("Other")
sc["mfr_GE"] = (mf == "GE").astype(float)
sc["mfr_Philips"] = (mf == "Philips").astype(float)
sc["mfr_other"] = (~mf.isin(["Siemens", "GE", "Philips"])).astype(float)
man = man.merge(sc[["file_id", "scan_3T", "mfr_GE", "mfr_Philips", "mfr_other"]], on="file_id", how="left")

# CAT12 volumes
tiv = pd.read_csv(CAT / "PPMI_TIV_and_ch4_by_subject.csv", low_memory=False)
tiv["PATNO"] = tiv["subject"].str.replace("sub-", "", regex=False).astype(int)
gm = pd.read_csv(CAT / "PPMI_baseline_neuromorphometrics_Vgm.csv", low_memory=False)
roi = [c for c in gm.columns if c != "file_id"]
NON_GM = {"Cerebellum White Matter", "Cerebral White Matter", "Inf Lat Vent", "Lateral Ventricle", "vessel"}
pairs = sorted({c.split(" ", 1)[1] for c in roi if c.startswith(("Left ", "Right "))} - NON_GM)
vol = pd.DataFrame({"file_id": gm["file_id"], "CAT_GM_total": gm[roi].sum(axis=1)})
for p in pairs:
    vol[f"CAT_GM_{p}"] = gm[f"Left {p}"] + gm[f"Right {p}"]
cat = (man[["PATNO", "file_id", "scan_3T", "mfr_GE", "mfr_Philips", "mfr_other"]]
       .merge(tiv[["PATNO", "tiv", "ch4"]], on="PATNO", how="left")
       .merge(vol, on="file_id", how="left")
       .rename(columns={"tiv": "CAT_TIV", "ch4": "CAT_Ch4"}))
assert cat["PATNO"].is_unique
out = out.merge(cat.drop(columns="file_id"), on="PATNO", how="left")
log(f"CAT12 in the population: {out['CAT_TIV'].notna().sum()}; {len(pairs)} bilateral gray matter structures")
dictionary.append({"var": "CAT_GM_total", "family": "CAT12 total volume", "label": "Total gray matter (CAT12)",
                   "covariates": "age+sex+TIV+scanner"})
for p in pairs:
    dictionary.append({"var": f"CAT_GM_{p}", "family": "CAT12 regional volume", "label": p,
                       "covariates": "age+sex+TIV+scanner"})

# FLAIR WMH
w = pd.read_csv(config.WMH_FILE, low_memory=False)
q = pd.read_csv(config.WMH_QC_FILE, low_memory=False)
w = w.merge(q[["PATNO", "EVENT_ID", "AGE_AT_VISIT", "VERDICT"]], on=["PATNO", "EVENT_ID"], how="left")
w = w[w["PATNO"].isin(cohort["PATNO"]) & (w["EVENT_ID"] == "BL")].drop_duplicates("PATNO")
age_bl = cohort.set_index("PATNO")["AGE_AT_VISIT"]
ok_time = (w["AGE_AT_VISIT"] - w["PATNO"].map(age_bl)).abs() <= 0.5
ok_qc = w["VERDICT"].astype(str).str.startswith("ACCEPT")
w = w[ok_time & ok_qc].copy()
w["WMH_log1p_TLV"] = np.log1p(w["WMH_TLV_ML"])
out = out.merge(w[["PATNO", "WMH_log1p_TLV", "WMH_TLV_ML"]], on="PATNO", how="left")
log(f"FLAIR WMH: {out['WMH_log1p_TLV'].notna().sum()}")
dictionary.append({"var": "WMH_log1p_TLV", "family": "White matter hyperintensities",
                   "label": "FLAIR WMH volume, log(1 + mL)", "covariates": "age+sex"})
# Ch4 is modeled with the regional volumes; it replaces the broader neuromorphometrics basal forebrain label
dictionary.append({"var": "CAT_Ch4", "family": "CAT12 regional volume",
                   "label": "Ch4 nucleus basalis of Meynert (Julich)", "covariates": "age+sex+TIV+scanner"})

assert len(out) == len(cohort) and out["PATNO"].is_unique
out.to_csv(IMAGING_FILE, index=False)
pd.DataFrame(dictionary).to_csv(DICTIONARY_FILES[1], index=False)
log.save()
