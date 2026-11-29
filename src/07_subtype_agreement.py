"""Agreement between the baseline and year-5 subtypes: unweighted Cohen's kappa with a bootstrap 95% CI
(5,000 participant-level resamples, percentile interval), for the three subtypes and for DM-PD vs the rest.

Writes logs/07_subtype_agreement.log.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import FRAME_FILE, Logger

log = Logger("07_subtype_agreement.log")
SEED = 20261126
df = pd.read_csv(FRAME_FILE, low_memory=False)
d = df.dropna(subset=["dm_bl", "dm_y5"])
a = d[["subtype_bl", "subtype_y5", "dm_bl", "dm_y5"]].to_numpy()
rng = np.random.default_rng(SEED)
b3, b2 = [], []
for _ in range(5000):
    s = a[rng.integers(0, len(a), len(a))]
    b3.append(cohen_kappa_score(s[:, 0], s[:, 1]))
    b2.append(cohen_kappa_score(s[:, 2].astype(int), s[:, 3].astype(int)))
log(f"n = {len(d)}")
log(pd.crosstab(d.subtype_bl, d.subtype_y5, margins=True))
k3, k2 = cohen_kappa_score(d.subtype_bl, d.subtype_y5), cohen_kappa_score(d.dm_bl, d.dm_y5)
log("kappa three subtypes %.2f (%.2f-%.2f)" % (k3, *np.percentile(b3, [2.5, 97.5])))
log("kappa DM-PD vs other %.2f (%.2f-%.2f)" % (k2, *np.percentile(b2, [2.5, 97.5])))
log.save()
