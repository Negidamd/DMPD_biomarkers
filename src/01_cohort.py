"""Analysis population: enrolled PPMI participants with Parkinson's disease and a baseline visit.

Writes data/population.csv (baseline covariates, subtype inputs, fluids, SAA status, genotypes)
and tables/participant_flow.csv.
"""
import pandas as pd

from common import (config, ENROLLED_STATUSES, POPULATION_FILE, RBDSQ_ITEMS, TAB_DIR, Logger, read_raw,
                    scopa_ppmi_scores)

log = Logger("01_cohort.log")
FLUID = ["CSF_ABeta42", "CSF_pTau", "CSF_tTau", "CSF_aSyn", "CSF_NfL", "CSF_GFAP", "Plasma_NfL", "Plasma_GFAP"]
KEEP = (["PATNO", "EVENT_ID", "COHORT_DEFINITION", "AGE_AT_VISIT", "SEX", "EDUCYRS", "NP2PTOT", "NP3TOT",
         "NP3TOT_OFF", "NP3TOT_ON", "MCATOT", "SAA_Status_Combined", "GBA", "LRRK2", "SNCA", "APOE"]
        + FLUID + RBDSQ_ITEMS)

m = pd.read_csv(config.PPMI_MASTER, usecols=lambda c: c in set(KEEP), low_memory=False)
# COHORT_DEFINITION follows PPMI's current consensus diagnosis, so participants whose diagnosis changed away
# from PD are not in this group.
pdm = m[m["COHORT_DEFINITION"] == "Parkinson's Disease"]
n_pd = pdm["PATNO"].nunique()
bl = pdm[pdm["EVENT_ID"] == "BL"].drop_duplicates("PATNO").copy()
n0 = len(bl)
flow = [{"step": "PPMI participants labeled Parkinson's disease", "n": n_pd, "removed": "", "reason": ""},
        {"step": "With a baseline visit", "n": n0, "removed": n_pd - n0, "reason": "no baseline visit"}]

bl = bl[bl["AGE_AT_VISIT"].notna() & bl["SEX"].isin([0, 1])]
flow.append({"step": "With age and sex recorded", "n": len(bl), "removed": n0 - len(bl),
             "reason": "age or sex missing"})

# Screen failures, exclusions, baseline withdrawals and participants who declined never completed enrollment.
status = (read_raw("Participant_Status", usecols=["PATNO", "ENROLL_STATUS"])
          .drop_duplicates("PATNO").set_index("PATNO")["ENROLL_STATUS"])
bl["ENROLL_STATUS"] = bl["PATNO"].map(status)
n1 = len(bl)
not_enrolled = bl.loc[~bl["ENROLL_STATUS"].isin(ENROLLED_STATUSES), "ENROLL_STATUS"].fillna("status missing").value_counts()
bl = bl[bl["ENROLL_STATUS"].isin(ENROLLED_STATUSES)].copy()
flow.append({"step": "Enrolled in PPMI (analysis population)", "n": len(bl), "removed": n1 - len(bl),
             "reason": "never enrolled: " + ", ".join(f"{k.lower()} {v}" for k, v in not_enrolled.items())})
flow = pd.DataFrame(flow)
flow.to_csv(TAB_DIR / "participant_flow.csv", index=False)
log(flow.to_string(index=False))

bl["sex_binary"] = bl["SEX"].astype(int)
# Part III: off medication, else untreated, else on medication
bl["NP3TOT_BEST"] = bl["NP3TOT_OFF"].combine_first(bl["NP3TOT"]).combine_first(bl["NP3TOT_ON"])
sc = scopa_ppmi_scores()
bl = bl.merge(sc.loc[sc["EVENT_ID"] == "BL", ["PATNO", "SCOPA_PPMI"]], on="PATNO", how="left")
bl["SCOPA_AUT_TOTAL"] = bl["SCOPA_PPMI"]
bl["rbdsq12_bl"] = bl[RBDSQ_ITEMS].sum(axis=1, min_count=6)
bl["motor_bl"] = bl["NP2PTOT"] + bl["NP3TOT_BEST"]
bl["moca_bl"], bl["scopa_bl"] = bl["MCATOT"], bl["SCOPA_AUT_TOTAL"]
log(f"\nSCOPA-AUT total at baseline: {int(bl['SCOPA_AUT_TOTAL'].notna().sum())} of {len(bl)}")

cols = (["PATNO", "ENROLL_STATUS", "AGE_AT_VISIT", "SEX", "sex_binary", "EDUCYRS", "NP2PTOT", "NP3TOT_BEST",
         "MCATOT", "SCOPA_AUT_TOTAL", "motor_bl", "moca_bl", "scopa_bl", "rbdsq12_bl", "SAA_Status_Combined",
         "GBA", "LRRK2", "SNCA", "APOE"] + FLUID)
out = bl[cols].sort_values("PATNO").reset_index(drop=True)
out.to_csv(POPULATION_FILE, index=False)
log(f"Analysis population: {len(out)}")
log.save()
