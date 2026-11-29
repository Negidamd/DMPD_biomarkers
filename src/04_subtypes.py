"""Subtype in each disease year (diffuse-malignant, intermediate, mild motor-predominant).

Disease year = floor(years since diagnosis) + 1; visits within a disease year are averaged per participant.
Motor inputs are MDS-UPDRS Part II, Part III off medication or untreated (never on), and the PIGD/TD ratio from
the same examination (mean of 5 PIGD items / mean of 11 tremor items, all required; 0 if both means are 0; 4.40
if only the tremor mean is 0; winsorized at 4.40). Each input is converted to a mid-rank percentile (0-100) of
the reference cohort distribution for the same disease year, and the motor composite is their mean.

Thresholds come from the reference cohort (Negida et al., Mov Disord Clin Pract 2026), year by year: motor
composite > P75, RBDSQ > P75, SCOPA-AUT > P75, MoCA < P25. Years 1-5 reproduce the published values; years 6-10
use the same procedure in the same cohort.
  DM-PD: worst motor and at least one non-motor domain in the worst quartile, or all three non-motor domains.
  MMP:   all four scores strictly on the favourable side of their thresholds.
  IM:    everyone else with complete data (a score exactly at a threshold is neither worst nor favourable).
SCOPA-AUT is scored by the PPMI definition; its threshold is the published one (complete-case totals).

Baseline subtype: the disease year that contains the baseline visit, if it is disease year 1 or 2. Follow-up
subtypes (years 5 and 10) only for participants whose baseline fell in disease years 1-2, and only when the
whole disease year had passed by the data download.

Writes data/subtypes.csv, data/patient_year_subtypes.csv and tables/reference_thresholds.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from common import (config, DATA_FREEZE, PATIENT_YEAR_FILE, POPULATION_FILE, REPO_DIR, SUBTYPE_FILE, TAB_DIR, Logger,
                    scopa_ppmi_scores)

log = Logger("04_subtypes.log")
CAP = 4.40
YEARS = range(1, 11)
BL_MAX_YEAR = 2
TD = ["NP2TRMR", "NP3PTRMR", "NP3PTRML", "NP3KTRMR", "NP3KTRML", "NP3RTARU", "NP3RTALU", "NP3RTALJ",
      "NP3RTARL", "NP3RTALL", "NP3RTCON"]
PIGD = ["NP3GAIT", "NP3FRZGT", "NP3PSTBL", "NP2WALK", "NP2FREZ"]
MOTOR = ("NP2", "NP3", "RATIO")
REN = {"NP2PTOT": "NP2", "NP3TOT_OFF_UNTREATED": "NP3", "ratio_off": "RATIO", "RBDSQ_13item": "RBD",
       "SCAU_TOTAL": "SCOPA_CC", "SCOPA_PPMI": "SCOPA", "SCOPA_21": "SCOPA21", "MCATOT": "MOCA"}


def ou(c):
    return c if c.startswith("NP2") else f"{c}_OFF_UNTREATED"


COLS = (["PATNO", "EVENT_ID", "DISEASE_DUR_YRS", "PDDXDT", "NP2PTOT", "NP3TOT_OFF_UNTREATED", "RBDSQ_13item",
         "SCAU_TOTAL", "MCATOT"] + [ou(c) for c in TD + PIGD])


def build_visits(master_path, ids, raw_dir=None, suffix=None):
    """Visit rows with subtype inputs, and disease-year means, for the given participants."""
    m = pd.read_csv(master_path, usecols=lambda c: c in set(COLS) | {"AGE_QC_FLAG"}, low_memory=False)
    m = m[m["PATNO"].isin(ids)].copy()
    if "AGE_QC_FLAG" in m.columns:
        # visits whose recorded age, and so disease year, is unreliable (flag present in newer merged files)
        log(f"{Path(master_path).name}: visits dropped for an unreliable age: {int(m['AGE_QC_FLAG'].eq(1).sum())}")
        m = m[m["AGE_QC_FLAG"].ne(1)].drop(columns="AGE_QC_FLAG")
    n = len(m)
    m = m.merge(scopa_ppmi_scores(raw_dir, suffix)[["PATNO", "EVENT_ID", "SCOPA_PPMI", "SCOPA_21"]],
                on=["PATNO", "EVENT_ID"], how="left")
    assert len(m) == n
    t, g = m[[ou(c) for c in TD]], m[[ou(c) for c in PIGD]]
    ts = t.mean(axis=1).where(t.notna().all(axis=1))
    gs = g.mean(axis=1).where(g.notna().all(axis=1))
    r = (gs / ts).replace([np.inf, -np.inf], np.nan)
    r = r.where(~((ts == 0) & (gs > 0)), CAP)
    m["ratio_off"] = r.where(~((ts == 0) & (gs == 0)), 0.0).clip(upper=CAP)
    m["year"] = np.floor(m["DISEASE_DUR_YRS"]) + 1
    bl_dur = m[m["EVENT_ID"] == "BL"].drop_duplicates("PATNO").set_index("PATNO")["DISEASE_DUR_YRS"]
    m = m[m["year"].between(1, 15)]
    v = m.rename(columns=REN)
    a = v.groupby(["PATNO", "year"])[list(REN.values())].mean().reset_index()
    return v, a, bl_dur


def pct_rank(x, refvals):
    """Mid-rank percentile (0-100) of each x within refvals; NaN stays NaN."""
    rv = np.sort(np.asarray(refvals[~np.isnan(refvals)], dtype=float))
    x = np.asarray(x, dtype=float)
    lo = np.searchsorted(rv, x, side="left")
    hi = np.searchsorted(rv, x, side="right")
    out = 100.0 * (lo + 0.5 * (hi - lo)) / len(rv)
    return np.where(np.isnan(x), np.nan, out)


pop = pd.read_csv(POPULATION_FILE)
ref_ids = set(pd.read_csv(config.REFERENCE_IDS, usecols=["PATNO"]).PATNO)
log(f"Population {len(pop)}; reference cohort {len(ref_ids)}")
visits, annual, bl_dur_all = build_visits(config.PPMI_MASTER, set(pop["PATNO"]))
_, ref, _ = build_visits(config.REFERENCE_MASTER, ref_ids, config.REFERENCE_RAW_DIR, config.REFERENCE_RAW_SUFFIX)

# Thresholds in the reference cohort, checked against the published reference values
pub = pd.read_csv(REPO_DIR / "reference" / "reference_percentiles.csv")
t4 = pd.read_csv(REPO_DIR / "reference" / "cutoffs_years_1_to_5.csv").set_index("year_since_PD_diagnosis")
rows, checks = [], []
for y in YEARS:
    s = ref[ref["year"] == y]
    refv = {k: s[k].values for k in MOTOR}
    pr = pd.DataFrame({k: pct_rank(s[k].values, refv[k]) for k in MOTOR}, index=s.index)
    comp_p = pr.mean(axis=1).where(pr.notna().all(axis=1))
    st = {k: (s[k].mean(), s[k].std(ddof=0)) for k in MOTOR}
    z = pd.concat([(s[k] - st[k][0]) / st[k][1] for k in MOTOR], axis=1)
    comp_z = z.mean(axis=1).where(z.notna().all(axis=1))
    rows.append({"year": y, "n_composite": int(comp_p.notna().sum()),
                 "pctcomp_p75": comp_p.quantile(0.75), "zcomp_p75": comp_z.quantile(0.75),
                 **{f"{k}_mean": st[k][0] for k in MOTOR}, **{f"{k}_sd": st[k][1] for k in MOTOR},
                 "RBD_p75": s["RBD"].quantile(0.75), "SCOPA_p75": s["SCOPA_CC"].quantile(0.75),
                 "SCOPA21_p75": s["SCOPA21"].quantile(0.75), "n_scopa_cc": int(s["SCOPA_CC"].notna().sum()),
                 "n_scopa21": int(s["SCOPA21"].notna().sum()),
                 "MOCA_p25": s["MOCA"].quantile(0.25), "published_range": y <= 5})
    p = pub[pub["year"] == y].set_index("scale_col")
    for k, c in (("NP2", "NP2PTOT"), ("NP3", "NP3TOT_OFF_UNTREATED")):
        checks.append(abs(round(st[k][0], 3) - p.loc[c, "mean"]) < 0.0015
                      and abs(round(st[k][1], 3) - p.loc[c, "sd"]) < 0.0015)
    for k, c, qq in (("RBD", "RBDSQ_13item", .75), ("SCOPA_CC", "SCAU_TOTAL", .75), ("MOCA", "MCATOT", .25)):
        checks.append(abs(s[k].quantile(qq) - p.loc[c, "cutoff_value"]) < 0.01)
thr = pd.DataFrame(rows).set_index("year")
log(f"Published reference values reproduced: {sum(checks)}/{len(checks)}")
if sum(checks) != len(checks):
    raise RuntimeError("Published reference values not reproduced")
REFV = {y: {k: ref.loc[ref["year"] == y, k].values for k in MOTOR} for y in YEARS}
out_thr = thr.reset_index()
out_thr["published_T4_composite_z"] = out_thr["year"].map(t4["composite_motor_z_75th"])
out_thr.to_csv(TAB_DIR / "reference_thresholds.csv", index=False)
log(thr[["n_composite", "pctcomp_p75", "RBD_p75", "SCOPA_p75", "MOCA_p25"]].round(2).to_string())


def classify(d):
    out = pd.Series(np.nan, index=d.index, dtype="object")
    for y, gg in d.groupby("year"):
        y = int(y)
        if y not in thr.index:
            continue
        rr = thr.loc[y]
        pr = pd.DataFrame({k: pct_rank(gg[k].values, REFV[y][k]) for k in MOTOR}, index=gg.index)
        comp = pr.mean(axis=1).where(pr.notna().all(axis=1))
        cm, cr, cs, cmo = rr.pctcomp_p75, rr.RBD_p75, rr.SCOPA_p75, rr.MOCA_p25
        has = comp.notna() & gg["RBD"].notna() & gg["SCOPA"].notna() & gg["MOCA"].notna()
        worst_motor = comp > cm
        nm = (gg["RBD"] > cr).astype(int) + (gg["SCOPA"] > cs).astype(int) + (gg["MOCA"] < cmo).astype(int)
        dm = (worst_motor & (nm >= 1)) | (nm == 3)
        mmp = (comp < cm) & (gg["RBD"] < cr) & (gg["SCOPA"] < cs) & (gg["MOCA"] > cmo)
        lab = pd.Series(np.where(dm, "DM", np.where(mmp, "MMP", "IM")), index=gg.index)
        out.loc[gg.index] = lab.where(has)
    return out


pa = annual[annual["PATNO"].isin(pop["PATNO"])].copy()
pa["subtype"] = classify(pa)
classified = pa.dropna(subset=["subtype"])
log(f"\nParticipant-years classified: {len(classified)} ({classified['PATNO'].nunique()} participants)")
log(classified.groupby("year")["subtype"].value_counts(normalize=True).unstack().round(3).to_string())

# Baseline, year 5 and year 10
pv = visits[visits["PATNO"].isin(pop["PATNO"])]
blv = pv[pv["EVENT_ID"] == "BL"].drop_duplicates("PATNO").set_index("PATNO")
out = pop[["PATNO", "motor_bl", "moca_bl", "scopa_bl", "rbdsq12_bl"]].copy()
out["bl_disease_year"] = out["PATNO"].map(blv["year"])
key = pa.set_index(["PATNO", "year"])


def pick(p, y, col):
    try:
        return key.loc[(p, y), col]
    except KeyError:
        return np.nan


def has_score(p, y, col):
    return (p, y) in key.index and bool(pd.notna(key.loc[(p, y), col]))


out["subtype_bl"] = [pick(p, y, "subtype") if y == y and y <= BL_MAX_YEAR else np.nan
                     for p, y in zip(out.PATNO, out.bl_disease_year)]
out["subtype_y5"] = [pick(p, 5, "subtype") for p in out.PATNO]
out["subtype_y10"] = [pick(p, 10, "subtype") for p in out.PATNO]
for t in ("bl", "y5", "y10"):
    out[f"dm_{t}"] = out[f"subtype_{t}"].map({"DM": 1, "IM": 0, "MMP": 0})

# reason for a missing baseline subtype
reason = []
for p, y, lab in zip(out.PATNO, out.bl_disease_year, out.subtype_bl):
    if pd.notna(lab):
        reason.append("classified")
    elif pd.isna(bl_dur_all.get(p, np.nan)):
        reason.append("no_dx_date")
    elif y != y or y > BL_MAX_YEAR:                # NaN when beyond disease year 15
        reason.append("2_or_more_years")
    elif not (has_score(p, y, "NP2") and has_score(p, y, "NP3") and has_score(p, y, "RATIO")):
        reason.append("no_motor_score")
    else:
        reason.append("no_nonmotor_score")
out["bl_status"] = reason
log("\nBaseline subtype: " + ", ".join(f"{k} {v}" for k, v in out["bl_status"].value_counts().items()))
log(f"Baseline (disease years 1-{BL_MAX_YEAR}): {int(out['dm_bl'].notna().sum())} classified, "
    f"{int(out['dm_bl'].sum())} DM-PD ({100 * out['dm_bl'].mean():.1f}%)")

dx = pd.to_datetime(pv.drop_duplicates("PATNO").set_index("PATNO")["PDDXDT"], format="mixed", errors="coerce")
yrs_dx = (DATA_FREEZE - out["PATNO"].map(dx)).dt.days / 365.25
out["eligible_y5"], out["eligible_y10"] = (yrs_dx >= 5).astype(int), (yrs_dx >= 10).astype(int)
# Follow-up subtypes only for participants whose baseline visit (and baseline markers) fell in disease years 1-2,
# only when the whole disease year had passed by the data download, and only from a later disease year than
# the baseline subtype.
late = out["bl_disease_year"].isna() | (out["bl_disease_year"] > BL_MAX_YEAR)
for tag, y in (("y5", 5), ("y10", 10)):
    out.loc[late, [f"subtype_{tag}", f"dm_{tag}"]] = np.nan
    out.loc[late, f"eligible_{tag}"] = 0
    drop = out[f"eligible_{tag}"].eq(0) | out["bl_disease_year"].eq(y)
    out.loc[drop, [f"subtype_{tag}", f"dm_{tag}"]] = np.nan
    el = out[f"eligible_{tag}"] == 1
    log(f"Disease year {y}: eligible {int(el.sum())}, classified {int(out[f'dm_{tag}'].notna().sum())}, "
        f"DM-PD {int(out[f'dm_{tag}'].sum())}")
for tag in ("y5", "y10"):
    s = out.dropna(subset=["subtype_bl", f"subtype_{tag}"])
    log(f"\nBaseline to disease year {tag[1:]} (n = {len(s)}):")
    log(pd.crosstab(s["subtype_bl"], s[f"subtype_{tag}"]).to_string())
out.to_csv(SUBTYPE_FILE, index=False)

# One row per participant-year with a subtype (years 1-10), for the analysis across disease years
py = pa.loc[pa["subtype"].notna() & pa["year"].between(1, 10), ["PATNO", "year", "subtype"]].copy()
py["dm"] = py["subtype"].map({"DM": 1, "IM": 0, "MMP": 0})
py["bl_disease_year"] = py["PATNO"].map(out.set_index("PATNO")["bl_disease_year"])
py["yrs_dx_at_freeze"] = py["PATNO"].map(pd.Series(yrs_dx.values, index=out["PATNO"].values))
py.to_csv(PATIENT_YEAR_FILE, index=False)
log(f"\nParticipant-year subtypes (years 1-10): {len(py)} rows, {py.PATNO.nunique()} participants")
log.save()
