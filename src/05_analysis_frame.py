"""Analysis frame (one row per participant), marker transformations, Table 1, subtype stability and follow-up.

Transformation rule, fixed before modeling: fluid concentrations, SAA kinetic parameters and gray matter volumes
that are strictly positive with skewness > 1 in the available baseline sample are log transformed. DaT SBR and
cortical thickness stay on their native scale.

Writes data/analysis_frame.csv and tables/transformations.csv, table1_baseline.csv, subtype_stability.csv,
followup_observed_vs_not.csv.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu
from sklearn.metrics import cohen_kappa_score

from common import (config, BASELINE_FILE, FRAME_FILE, IMAGING_FILE, POPULATION_FILE, SUBTYPE_FILE, TAB_DIR, Logger,
                    load_dictionary, read_raw)

log = Logger("05_analysis_frame.log")
TP_LABEL = {"Y5": "Year 5 from diagnosis", "Y10": "Year 10 from diagnosis"}
LOG_FAMILIES = ("CSF and plasma", "SAA kinetics", "FreeSurfer volume", "CAT12 total volume", "CAT12 regional volume")

pop = pd.read_csv(POPULATION_FILE)
lon = pd.read_csv(SUBTYPE_FILE)
bio = pd.read_csv(BASELINE_FILE).merge(pd.read_csv(IMAGING_FILE), on="PATNO", how="left")
dic = load_dictionary()

df = (pop[["PATNO", "AGE_AT_VISIT", "sex_binary", "NP3TOT_BEST", "MCATOT", "SCOPA_AUT_TOTAL"]]
      .rename(columns={"AGE_AT_VISIT": "age", "sex_binary": "male", "NP3TOT_BEST": "updrs3",
                       "MCATOT": "moca", "SCOPA_AUT_TOTAL": "scopa"})
      .merge(lon, on="PATNO").merge(bio, on="PATNO"))
assert len(df) == len(pop)
df["sporadic"] = ((df["GEN_GBA"] != 1) & (df["GEN_LRRK2"] != 1) & (df["GEN_SNCA"] != 1)).astype(int)
df = df.rename(columns={"MRI_eTIV": "eTIV"})
df["mri_qc"] = np.log(df["MRI_SurfaceHoles"])


def fmt_p(p):
    if pd.isna(p):
        return "—"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def is_binary(s):
    return set(s.dropna().unique()) <= {0, 1}


tr = []
for _, r in dic.iterrows():
    x = df[r["var"]].dropna()
    if is_binary(x) or len(x) == 0:
        continue
    sk = x.skew()
    logged = bool(r["family"] in LOG_FAMILIES and x.min() > 0 and sk > 1)
    if logged:
        df[r["var"]] = np.log(df[r["var"]])
    tr.append({"var": r["var"], "label": r["label"], "family": r["family"], "n": len(x),
               "skewness_raw": round(sk, 2), "log_transformed": logged,
               "skewness_after": round(df[r["var"]].dropna().skew(), 2)})
tr = pd.DataFrame(tr)
tr.to_csv(TAB_DIR / "transformations.csv", index=False)
log("Log transformed: " + ", ".join(tr.loc[tr["log_transformed"], "label"]))
df.to_csv(FRAME_FILE, index=False)

# Follow-up subtype observed vs not, among participants eligible for it
rows = []
for t in (5, 10):
    el = df[df[f"eligible_y{t}"] == 1].copy()
    el["obs"] = el[f"dm_y{t}"].notna().astype(int)
    for v, lab in [("age", "Age"), ("male", "Male"), ("motor_bl", "Motor (UPDRS II+III)"), ("moca_bl", "MoCA"),
                   ("scopa_bl", "SCOPA-AUT"), ("rbdsq12_bl", "RBDSQ"), ("dm_bl", "DM-PD at BL")]:
        a, b = el.loc[el.obs == 1, v].dropna(), el.loc[el.obs == 0, v].dropna()
        if is_binary(el[v]):
            p = chi2_contingency([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1]
            s1, s0 = f"{100 * a.mean():.1f}%", f"{100 * b.mean():.1f}%"
        else:
            p = mannwhitneyu(a, b).pvalue
            s1, s0 = f"{a.mean():.1f} ± {a.std():.1f}", f"{b.mean():.1f} ± {b.std():.1f}"
        rows.append({"visit": TP_LABEL[f"Y{t}"], "variable": lab, "observed": s1, "not observed": s0,
                     "p": fmt_p(p), "n_obs": int(el.obs.sum()), "n_not": int((1 - el.obs).sum())})
pd.DataFrame(rows).to_csv(TAB_DIR / "followup_observed_vs_not.csv", index=False)

# Table 1 by baseline subtype
m = pd.read_csv(config.PPMI_MASTER, low_memory=False,
                usecols=["PATNO", "EVENT_ID", "NP1RTOT", "NP1PTOT", "NP4TOT", "NHY_OFF", "NHY", "NHY_ON",
                         "DISEASE_DUR_YRS", "UPSIT_PRCNTGE", "PDMEDYN", "ENROLL_DATE"])
blm = m[m["EVENT_ID"] == "BL"].drop_duplicates("PATNO")
blm["updrs1"] = blm["NP1RTOT"] + blm["NP1PTOT"]
blm["hy"] = blm["NHY_OFF"].combine_first(blm["NHY"]).combine_first(blm["NHY_ON"])
t1 = (df.merge(blm[["PATNO", "updrs1", "NP4TOT", "hy", "DISEASE_DUR_YRS", "UPSIT_PRCNTGE", "PDMEDYN", "ENROLL_DATE"]],
               on="PATNO", how="left")
      .merge(pop[["PATNO", "NP2PTOT", "EDUCYRS"]], on="PATNO", how="left"))

# LEDD at the baseline visit from the medication log. A drug counts when its start month is on or before the
# baseline month and it has no stop month or stops on or after it; COMT inhibitors ("LD x f") add f times the
# levodopa LEDD active at the same time. Baseline month = median month of the baseline MDS-UPDRS II, III, MoCA
# and SCOPA-AUT forms, else the enrollment month.
ld = read_raw("LEDD_Concomitant_Medication_Log")
ld["start"] = pd.to_datetime(ld["STARTDT"], format="%m/%Y", errors="coerce")
ld["stop"] = pd.to_datetime(ld["STOPDT"], format="%m/%Y", errors="coerce")
forms = []
for f in ("MDS-UPDRS_Part_III", "MDS_UPDRS_Part_II__Patient_Questionnaire", "Montreal_Cognitive_Assessment__MoCA_",
          "SCOPA-AUT"):
    x = read_raw(f, usecols=["PATNO", "EVENT_ID", "INFODT"])
    forms.append(x[x["EVENT_ID"] == "BL"])
forms = pd.concat(forms)
forms["dt"] = pd.to_datetime(forms["INFODT"], format="%m/%Y", errors="coerce")
bl_date = forms.dropna(subset=["dt"]).groupby("PATNO")["dt"].median()
bl_date = t1["PATNO"].map(bl_date).fillna(pd.to_datetime(t1["ENROLL_DATE"], format="mixed", errors="coerce"))
bl_date = pd.Series(bl_date.values, index=t1["PATNO"].values)
ld = ld[ld["PATNO"].isin(bl_date.index)].copy()
ld["bl"] = ld["PATNO"].map(bl_date)
act = ld[(ld["start"] <= ld["bl"]) & (ld["stop"].isna() | (ld["stop"] >= ld["bl"]))].copy()
act["num"] = pd.to_numeric(act["LEDD"], errors="coerce")
act["comt"] = pd.to_numeric(act["LEDD"].astype(str).str.extract(r"LD x ([0-9.]+)")[0], errors="coerce")
levo = act[act["LEDTRT"].astype(str).str.contains("levodopa|stalevo|rytary|sinemet|duopa", case=False)]
levo_sum = levo.groupby("PATNO")["num"].sum()
total = act.groupby("PATNO")["num"].sum().add(act.groupby("PATNO")["comt"].sum().mul(levo_sum, fill_value=0), fill_value=0)
t1["LEDD_BL"] = t1["PATNO"].map(total).where(t1["PDMEDYN"] == 1)
t1.loc[t1["LEDD_BL"].le(0), "LEDD_BL"] = np.nan
log(f"LEDD at baseline: treated {int((t1['PDMEDYN'] == 1).sum())}, with an active logged medication "
    f"{int(t1['LEDD_BL'].notna().sum())}")

t1["np4"] = t1["NP4TOT"].fillna(0).where(t1["NP4TOT"].notna() | (t1["PDMEDYN"] == 0))
t1["updrs_total"] = t1["updrs1"] + t1["NP2PTOT"] + t1["updrs3"] + t1["np4"]
t1["on_tx"] = t1["PDMEDYN"]
t1["enrolled_ppmi2"] = (pd.to_datetime(t1["ENROLL_DATE"], format="mixed", errors="coerce") >= "2020-01-01").astype(float)
t1["hy_ge3"] = (t1["hy"] >= 3).astype(float).where(t1["hy"].notna())
TABLE1 = [
    ("Demographics", None, None),
    ("Age, years", "age", "cont"), ("Male sex", "male", "bin"), ("Education, years", "EDUCYRS", "cont"),
    ("Clinical", None, None),
    ("Disease duration from diagnosis, years", "DISEASE_DUR_YRS", "skew"),
    ("Hoehn and Yahr stage ≥ 3", "hy_ge3", "bin"),
    ("Receiving dopaminergic therapy at baseline", "on_tx", "bin"),
    ("LEDD at baseline, mg/day (treated only)", "LEDD_BL", "skew"),
    ("MDS-UPDRS", None, None),
    ("Part I (non-motor experiences)", "updrs1", "skew"), ("Part II (motor experiences)", "NP2PTOT", "skew"),
    ("Part III (motor examination)", "updrs3", "cont"), ("Part IV (motor complications)", "np4", "cont"),
    ("Total (Parts I–IV)", "updrs_total", "cont"),
    ("Non-motor (subtype domains)", None, None),
    ("MoCA", "moca_bl", "skew"), ("SCOPA-AUT", "scopa_bl", "skew"), ("RBDSQ (12 items)", "rbdsq12_bl", "skew"),
    ("UPSIT percentile", "UPSIT_PRCNTGE", "skew"),
    ("Cohort", None, None),
    ("Enrolled 2020 or later (PPMI 2.0)", "enrolled_ppmi2", "bin"),
    ("GBA, LRRK2, or SNCA variant carrier", "sporadic", "bin_inv"),
]


def summary(x, kind):
    if len(x) == 0:
        return "–"
    if kind == "cont":
        return f"{x.mean():.1f} ± {x.std():.1f}"
    if kind == "skew":
        return f"{x.median():.1f} [{x.quantile(.25):.1f}, {x.quantile(.75):.1f}]"
    return f"{int(x.sum())} ({100 * x.mean():.1f}%)"


def table1(data, grp, glabels):
    rows = []
    g1, g0 = data[data[grp] == 1], data[data[grp] == 0]
    for lab, v, kind in TABLE1:
        if v is None:
            rows.append({"Characteristic": lab})
            continue
        a, b = g1[v].dropna(), g0[v].dropna()
        miss = int(data.loc[data[grp].notna(), v].isna().sum())       # among the classified
        if len(a) == 0 or len(b) == 0:
            rows.append({"Characteristic": lab, glabels[0]: summary(a, kind), glabels[1]: summary(b, kind),
                         "p": "–", "Missing, n": miss if miss else ""})
            continue
        if kind in ("bin", "bin_inv"):
            if kind == "bin_inv":
                a, b = 1 - a, 1 - b
            ct = np.array([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])
            p = chi2_contingency(ct)[1] if ct.min() >= 5 else fisher_exact(ct)[1]
        else:
            p = mannwhitneyu(a, b).pvalue
        rows.append({"Characteristic": lab, glabels[0]: summary(a, "bin" if kind == "bin_inv" else kind),
                     glabels[1]: summary(b, "bin" if kind == "bin_inv" else kind), "p": fmt_p(p),
                     "Missing, n": miss if miss else ""})
    return pd.DataFrame(rows)


n1, n0 = int(t1["dm_bl"].sum()), int((t1["dm_bl"] == 0).sum())
tab1 = table1(t1, "dm_bl", [f"DM-PD (n = {n1:,})", f"Non-DM-PD (n = {n0:,})"])
tab1.to_csv(TAB_DIR / "table1_baseline.csv", index=False)
log(f"\nTable 1: DM-PD {n1}, non-DM-PD {n0}")

# Subtype stability between timepoints
stab = []
for a, b in (("bl", "y5"), ("bl", "y10"), ("y5", "y10")):
    d = df.dropna(subset=[f"dm_{a}", f"dm_{b}"])
    stay = d.loc[d[f"dm_{a}"] == 1, f"dm_{b}"]
    stab.append({"pair": f"{a.upper()} → {b.upper()}", "n": len(d),
                 "kappa_DM_vs_not": round(cohen_kappa_score(d[f"dm_{a}"], d[f"dm_{b}"]), 2),
                 "kappa_3_subtypes": round(cohen_kappa_score(d[f"subtype_{a}"], d[f"subtype_{b}"]), 2),
                 "DM_at_first_remaining_DM": f"{int(stay.sum())}/{int(d[f'dm_{a}'].sum())} ({100 * stay.mean():.1f}%)"})
stab = pd.DataFrame(stab)
stab.to_csv(TAB_DIR / "subtype_stability.csv", index=False)
log("\n" + stab.to_string(index=False))
log.save()
