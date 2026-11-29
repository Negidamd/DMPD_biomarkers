"""Baseline markers and DM-PD in each disease year 1-10.

Population: participants whose baseline visit fell in disease year 1 or 2, with a subtype in at least one disease
year 1-10; a disease year counts only when the whole year had passed before the data download.
Outcome: DM-PD vs non-DM-PD in each disease year, one record per participant-year.

GEE, binomial family, logit link, independence working correlation, robust standard errors clustered by
participant. Continuous markers and continuous covariates are standardized across the participants of each model
(one value per participant).
  M1 overall: dm ~ marker + disease year (categorical) + covariates        -> OR per SD
  M2 change:  M1 + marker x (disease year - 1)                              -> ratio of ORs per disease year
A model is fitted when at least 20 participants are DM-PD in at least one disease year.

Primary family (41 markers, one Benjamini-Hochberg correction over 82 tests): DaT SBR striatum, caudate, putamen;
CAT12 total gray matter and Ch4 volume; FreeSurfer thickness of 34 regions; CSF SAA status; T50 (SAA-positive).
Secondary family: the 58 other CAT12 regional volumes (116 tests, one BH correction).
Also: logistic models within each disease year; sensitivity analyses of the primary tests with q < 0.05; the other
baseline markers (M1, BH within family); FreeSurfer total gray matter as a check on the CAT12 measure.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from common import DM_MIN_N, FRAME_FILE, PATIENT_YEAR_FILE, TAB_DIR, Logger, load_dictionary

warnings.filterwarnings("ignore")
log = Logger("06_models_by_year.log")
BL_MAX_YEAR, MAX_YEAR = 2, 10

fr = pd.read_csv(FRAME_FILE, low_memory=False)
py = pd.read_csv(PATIENT_YEAR_FILE)
py = py[py["bl_disease_year"].between(1, BL_MAX_YEAR) & py["year"].between(1, MAX_YEAR)
        & (py["yrs_dx_at_freeze"] >= py["year"])]
dic = load_dictionary()
COV = {"age+sex": ["age", "male"], "age+sex+qc": ["age", "male", "mri_qc"],
       "age+sex+eTIV+qc": ["age", "male", "eTIV", "mri_qc"],
       "age+sex+TIV+scanner": ["age", "male", "CAT_TIV", "scan_3T", "mfr_GE", "mfr_Philips", "mfr_other"]}
SCANNER = ["scan_3T", "mfr_GE", "mfr_Philips", "mfr_other"]
SEVERITY = ["updrs3", "moca", "scopa"]
CONT_COV = {"age", "CAT_TIV", "eTIV", "mri_qc", "updrs3", "moca", "scopa"}

PRIMARY = (["DAT_STRIATUM_REF_CWM", "DAT_CAUDATE_REF_CWM", "DAT_PUTAMEN_REF_CWM", "CAT_GM_total", "CAT_Ch4"]
           + dic.loc[dic["family"].eq("Cortical thickness"), "var"].tolist() + ["SAA_CSF_POS", "SAA_KIN_T50"])
# Ch4 replaces the broader neuromorphometrics basal forebrain label
SECONDARY = dic.loc[dic["family"].eq("CAT12 regional volume") & ~dic["var"].isin(["CAT_Ch4", "CAT_GM_Basal Forebrain"]),
                    "var"].tolist()
assert len(PRIMARY) == 41 and len(SECONDARY) == 58, (len(PRIMARY), len(SECONDARY))
info = dic.drop_duplicates("var").set_index("var")

need = sorted(set(PRIMARY + SECONDARY + ["age", "male", "mri_qc", "CAT_TIV", "sporadic"] + SCANNER + SEVERITY))
d0 = py.merge(fr[["PATNO"] + need], on="PATNO", how="left")
log(f"Participant-years: {len(d0)} from {d0.PATNO.nunique()} participants; DM-PD records {int(d0.dm.sum())}, "
    f"participants ever DM-PD {d0.groupby('PATNO').dm.max().sum():.0f}")
by_year = d0.groupby("year").agg(n=("dm", "size"), n_dm=("dm", "sum")).reset_index()
by_year["pct_dm"] = (100 * by_year["n_dm"] / by_year["n"]).round(1)
by_year.to_csv(TAB_DIR / "participants_by_year.csv", index=False)
log(by_year.to_string(index=False))


def zs(s):
    return (s - s.mean()) / s.std()


def prep(d, x, covs):
    """Complete cases; marker and continuous covariates standardized over participants."""
    d = d[["PATNO", "year", "dm", x] + covs].dropna().copy()
    per = d.drop_duplicates("PATNO").set_index("PATNO")
    if not set(per[x].unique()) <= {0, 1}:
        d[x] = d["PATNO"].map(zs(per[x]))
    for c in covs:
        if c in CONT_COV:
            d[c] = d["PATNO"].map(zs(per[c]))
    # drop scanner indicators with fewer than 5 participants in either category
    covs = [c for c in covs if not (c in SCANNER and min(per[c].sum(), (1 - per[c]).sum()) < 5)]
    return d, covs


def gee(d, x, covs, interaction=False):
    yd = pd.get_dummies(d["year"].astype(int), prefix="yr", drop_first=True, dtype=float)
    yd = yd.loc[:, yd.sum() > 0]
    X = pd.concat([d[[x] + covs].astype(float), yd], axis=1)
    if interaction:
        X["int"] = d[x] * (d["year"] - 1)
    X = sm.add_constant(X)
    m = sm.GEE(d["dm"].astype(int), X, groups=d["PATNO"], family=sm.families.Binomial(),
               cov_struct=sm.cov_struct.Independence()).fit(maxiter=200)
    term = "int" if interaction else x
    b, se = m.params[term], m.bse[term]
    return dict(OR=np.exp(b), lo=np.exp(b - 1.96 * se), hi=np.exp(b + 1.96 * se), p=m.pvalues[term])


def fit_both(d_all, x, extra=(), years=None, subset=None):
    covs = COV[info.loc[x, "covariates"]] + list(extra)
    d = d_all if subset is None else d_all[subset(d_all)]
    if years is not None:
        d = d[d["year"].between(*years)]
    d, covs = prep(d, x, covs)
    max_dm = int(d.groupby("year").dm.sum().max()) if len(d) else 0
    base = dict(var=x, marker=info.loc[x, "label"], family=info.loc[x, "family"], n_part=d.PATNO.nunique(),
                n_records=len(d), n_dm_part=int(d.groupby("PATNO").dm.max().sum()), max_dm_per_year=max_dm)
    out = []
    for test, inter in (("overall", False), ("change_per_year", True)):
        r = dict(base, test=test, OR=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
        if max_dm >= DM_MIN_N:
            try:
                r.update(gee(d, x, covs, inter))
            except Exception as e:
                log(f"  model failed: {x} {test}: {e}")
        out.append(r)
    return out


def family_table(markers, label):
    t = pd.DataFrame([r for x in markers for r in fit_both(d0, x)])
    ok = t["p"].notna()
    t.loc[ok, "q"] = multipletests(t.loc[ok, "p"], method="fdr_bh")[1]
    log(f"\n{label}: {int(ok.sum())} of {len(t)} tests estimable; q < 0.05: {int((t.q < 0.05).sum())}")
    for test in ("overall", "change_per_year"):
        g = t[(t.test == test) & (t.q < 0.05)].sort_values("p")
        log(f"  {test}: {len(g)}")
        for _, r in g.iterrows():
            log(f"    {r.marker:40s} OR {r.OR:.2f} [{r.lo:.2f}, {r.hi:.2f}] p={r.p:.4f} q={r.q:.3f}")
    return t


prim = family_table(PRIMARY, "Primary (41 markers x 2 tests)")
prim.to_csv(TAB_DIR / "byyear_primary.csv", index=False)
sec = family_table(SECONDARY, "Secondary regional volumes (58 x 2)")
sec.to_csv(TAB_DIR / "byyear_secondary.csv", index=False)

# Logistic regression within each disease year (descriptive), years with >= 20 DM-PD and >= 20 non-DM-PD
rows = []
for x in PRIMARY + SECONDARY:
    covs0 = COV[info.loc[x, "covariates"]]
    for y in range(1, MAX_YEAR + 1):
        d, covs = prep(d0[d0["year"] == y], x, covs0)
        r = dict(var=x, marker=info.loc[x, "label"], year=y, n=len(d), n_dm=int(d.dm.sum()),
                 OR=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
        if r["n_dm"] >= DM_MIN_N and len(d) - r["n_dm"] >= DM_MIN_N:
            try:
                m = sm.Logit(d["dm"].astype(int), sm.add_constant(d[[x] + covs].astype(float))).fit(disp=0, maxiter=200)
                b, se = m.params[x], m.bse[x]
                r.update(OR=np.exp(b), lo=np.exp(b - 1.96 * se), hi=np.exp(b + 1.96 * se), p=m.pvalues[x])
            except Exception as e:
                log(f"  yearly model failed: {x} year {y}: {e}")
        rows.append(r)
pd.DataFrame(rows).to_csv(TAB_DIR / "byyear_yearly.csv", index=False)

# Sensitivity analyses of the primary tests with q < 0.05
SENS = {"Severity-adjusted": dict(extra=SEVERITY),
        "Sporadic PD only": dict(subset=lambda d: d["sporadic"] == 1),
        "Disease years 1-6": dict(years=(1, 6)),
        "Scanner-adjusted": dict(extra=SCANNER)}
sig = prim[prim.q < 0.05]
srows = []
for lab, kw in SENS.items():
    for x in sig["var"].unique():
        if lab == "Scanner-adjusted" and info.loc[x, "family"] != "Cortical thickness":
            continue          # CAT12 models already include the scanner covariates
        for r in fit_both(d0, x, **kw):
            if ((sig["var"] == x) & (sig["test"] == r["test"])).any():
                srows.append(dict(r, analysis=lab))
sens = pd.DataFrame(srows)
sens.to_csv(TAB_DIR / "byyear_sensitivity.csv", index=False)
log("\nSensitivity (same direction / p < 0.05 / available):")
for lab in SENS:
    s = sens[sens.analysis == lab].merge(sig[["var", "test", "OR"]], on=["var", "test"], suffixes=("", "_p"))
    log(f"  {lab:20s} {((s.OR < 1) == (s.OR_p < 1)).sum()} / {(s.p < 0.05).sum()} / {len(s)}")

# Other baseline markers (M1 only, BH within family)
DESC_FAM = ("CSF and plasma", "Genetics", "Polygenic score (GP2)", "SAA kinetics", "Nigral DTI",
            "White matter hyperintensities")
DESC_VARS = [v for v in dic.loc[dic["family"].isin(DESC_FAM), "var"].drop_duplicates() if v not in PRIMARY]
d0 = py.merge(fr[["PATNO"] + sorted(set(DESC_VARS + ["age", "male"]))], on="PATNO", how="left")
dt = pd.DataFrame([r for x in DESC_VARS for r in fit_both(d0, x) if r["test"] == "overall"])
for fam, g in dt[dt.p.notna()].groupby("family"):
    dt.loc[g.index, "q_family"] = multipletests(g["p"], method="fdr_bh")[1]
dt.to_csv(TAB_DIR / "byyear_descriptive.csv", index=False)
log("\nOther markers with q < 0.05: " + (", ".join(dt.loc[dt.q_family < 0.05, "marker"]) or "none"))

# FreeSurfer total gray matter as a check on CAT12 total gray matter: full sample and participants with both
fsv = ["MRI_VOL_TotalGrayVol", "CAT_GM_total", "age", "male", "eTIV", "mri_qc", "CAT_TIV"] + SCANNER
d0 = py.merge(fr[["PATNO"] + fsv], on="PATNO", how="left")
both = set(fr.dropna(subset=["MRI_VOL_TotalGrayVol", "CAT_GM_total"]).PATNO)
fsrows = []
for lab, x, sub in (("FreeSurfer, full sample", "MRI_VOL_TotalGrayVol", None),
                    ("CAT12, full sample", "CAT_GM_total", None),
                    ("FreeSurfer, participants with both", "MRI_VOL_TotalGrayVol", lambda d: d.PATNO.isin(both)),
                    ("CAT12, participants with both", "CAT_GM_total", lambda d: d.PATNO.isin(both))):
    r = [r for r in fit_both(d0, x, subset=sub) if r["test"] == "overall"][0]
    fsrows.append(dict(r, model=lab))
fsc = pd.DataFrame(fsrows)
fsc.to_csv(TAB_DIR / "byyear_freesurfer_check.csv", index=False)
r_fc = fr.loc[fr.PATNO.isin(both) & fr.PATNO.isin(py.PATNO), ["MRI_VOL_TotalGrayVol", "CAT_GM_total"]].corr().iloc[0, 1]
log("\nFreeSurfer check (overall model):")
for _, r in fsc.iterrows():
    log(f"  {r.model:36s} OR {r.OR:.2f} [{r.lo:.2f}, {r.hi:.2f}] p={r.p:.4f} ({r.n_part} participants)")
log(f"  r(FreeSurfer, CAT12 total gray matter) = {r_fc:.3f} in {len(both & set(py.PATNO))} participants")
log.save()
