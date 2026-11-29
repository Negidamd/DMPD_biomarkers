"""Check of the SCOPA-AUT scoring against PPMI's own totals.

A. our totals vs the `scopa` total of the PPMI Curated Data Cut (all cohorts, every participant-visit in both)
B. our totals vs the complete-case totals of the merged file (SCAU_TOTAL), analysis population
C. participants who gain a baseline total with the PPMI rule, by sex and age

Writes tables/scopa_scoring_check.csv and logs/12_check_scopa_scoring.log.
"""
import pandas as pd

from common import config, POPULATION_FILE, TAB_DIR, Logger, scopa_ppmi_scores

log = Logger("12_check_scopa_scoring.log")
sc = scopa_ppmi_scores()
rows = []

cur = pd.read_excel(config.CURATED_DATA_CUT, sheet_name=0, usecols=["PATNO", "EVENT_ID", "COHORT", "scopa"])
a = cur.merge(sc, on=["PATNO", "EVENT_ID"], how="inner")
both = a[a["scopa"].notna() & a["SCOPA_PPMI"].notna()]
same = int((both.scopa == both.SCOPA_PPMI).sum())
log(f"A. Curated Data Cut vs our total: {len(a)} participant-visits in both files; totals in both {len(both)}, "
    f"identical {same} ({100 * same / len(both):.2f}%)")
log(f"   PPMI total present, ours missing: {int((a.scopa.notna() & a.SCOPA_PPMI.isna()).sum())}; "
    f"ours present, PPMI missing: {int((a.scopa.isna() & a.SCOPA_PPMI.notna()).sum())}")
rows.append({"check": "PPMI curated scopa vs SCOPA_PPMI (all cohorts)", "n_compared": len(both), "identical": same})

pop = pd.read_csv(POPULATION_FILE)
m = pd.read_csv(config.PPMI_MASTER, usecols=["PATNO", "EVENT_ID", "SCAU_TOTAL", "AGE_AT_VISIT", "SEX"], low_memory=False)
m = m[m["PATNO"].isin(pop["PATNO"])].merge(sc, on=["PATNO", "EVENT_ID"], how="left")
b = m[m["SCAU_TOTAL"].notna() & m["SCOPA_PPMI"].notna()]
gain = m[m["SCAU_TOTAL"].isna() & m["SCOPA_PPMI"].notna()]
log(f"B. Merged-file totals vs ours, analysis population: in both {len(b)}, identical "
    f"{int((b.SCAU_TOTAL == b.SCOPA_PPMI).sum())}; visits gaining a total {len(gain)} ({gain.PATNO.nunique()} "
    f"participants), {int((gain.scopa_na == 1).sum())} with a 'not applicable' sexual item")
rows.append({"check": "Merged-file SCAU_TOTAL vs SCOPA_PPMI (analysis population)", "n_compared": len(b),
             "identical": int((b.SCAU_TOTAL == b.SCOPA_PPMI).sum())})

bl = m[m["EVENT_ID"] == "BL"]
g, k = bl[bl["SCAU_TOTAL"].isna() & bl["SCOPA_PPMI"].notna()], bl[bl["SCAU_TOTAL"].notna()]
log(f"C. Baseline totals {int(bl.SCAU_TOTAL.notna().sum())} -> {int(bl.SCOPA_PPMI.notna().sum())} of {len(bl)}")
for lab, x in (("gained", g), ("already scored", k)):
    log(f"   {lab} (n = {len(x)}): women {100 * (x.SEX == 0).mean():.1f}%, "
        f"age {x.AGE_AT_VISIT.mean():.1f} ± {x.AGE_AT_VISIT.std():.1f}")
rows.append({"check": "Baseline totals, analysis population: complete-case -> PPMI rule",
             "n_compared": int(bl.SCAU_TOTAL.notna().sum()), "identical": int(bl.SCOPA_PPMI.notna().sum())})
pd.DataFrame(rows).to_csv(TAB_DIR / "scopa_scoring_check.csv", index=False)
log.save()
