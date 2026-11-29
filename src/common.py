"""Paths, shared definitions and small helpers used by every script."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

REPO_DIR = config.REPO_DIR
DATA_DIR = Path(config.OUTPUT_DIR) / "data"
TAB_DIR = Path(config.OUTPUT_DIR) / "tables"
FIG_DIR = Path(config.OUTPUT_DIR) / "figures"
LOG_DIR = Path(config.OUTPUT_DIR) / "logs"
for _d in (DATA_DIR, TAB_DIR, FIG_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

POPULATION_FILE = DATA_DIR / "population.csv"
BASELINE_FILE = DATA_DIR / "baseline_markers.csv"
IMAGING_FILE = DATA_DIR / "imaging_markers.csv"
DICTIONARY_FILES = (DATA_DIR / "marker_dictionary_baseline.csv", DATA_DIR / "marker_dictionary_imaging.csv")
SUBTYPE_FILE = DATA_DIR / "subtypes.csv"
PATIENT_YEAR_FILE = DATA_DIR / "patient_year_subtypes.csv"
FRAME_FILE = DATA_DIR / "analysis_frame.csv"

DATA_FREEZE = pd.Timestamp(config.DATA_FREEZE)
DM_MIN_N = 20          # fewer DM-PD participants than this: descriptive only

ENROLLED_STATUSES = ("Enrolled", "Complete", "Withdrew", "Withdraw Deceased")
RBDSQ_ITEMS = ["DRMVIVID", "DRMAGRAC", "DRMNOCTB", "SLPLMBMV", "SLPINJUR", "DRMVERBL",
               "DRMFIGHT", "DRMUMV", "DRMOBJFL", "MVAWAKEN", "DRMREMEM", "SLPDSTRB"]
SCOPA_CORE = [f"SCAU{i}" for i in range(1, 22)]
SCOPA_SEX_MEN, SCOPA_SEX_WOMEN = ["SCAU22", "SCAU23"], ["SCAU24", "SCAU25"]


def raw_path(name, raw_dir=None, suffix=None):
    """Path of a PPMI study data table, e.g. raw_path("SCOPA-AUT")."""
    raw_dir = config.PPMI_RAW_DIR if raw_dir is None else raw_dir
    suffix = config.RAW_SUFFIX if suffix is None else suffix
    return Path(raw_dir) / f"{name}_{suffix}.csv"


def read_raw(name, **kw):
    return pd.read_csv(raw_path(name), low_memory=False, **kw)


def scopa_ppmi_scores(raw_dir=None, suffix=None):
    """SCOPA-AUT totals per participant-visit, scored by the PPMI derived-variable definition.

    Items 1-21 count 'use catheter' (9) as 3 points; the two sex-specific sexual items (men 22-23, women 24-25)
    count 'not applicable' (9) as 0. The total is missing if any of these 23 items is unanswered.
    SCOPA_21 is the sum of items 1-21 only.
    """
    scopa = pd.read_csv(raw_path("SCOPA-AUT", raw_dir, suffix), low_memory=False)
    # one visit is entered twice with identical answers in the November 2026 download
    scopa = scopa.drop_duplicates([c for c in scopa.columns if c not in ("REC_ID", "LAST_UPDATE", "ORIG_ENTRY")])
    sex = (pd.read_csv(raw_path("Demographics", raw_dir, suffix), usecols=["PATNO", "SEX"])
           .drop_duplicates("PATNO").set_index("PATNO")["SEX"])
    male = scopa["PATNO"].map(sex)                    # PPMI: 1 = male, 0 = female
    core = scopa[SCOPA_CORE].replace(9, 3)
    men, women = scopa[SCOPA_SEX_MEN], scopa[SCOPA_SEX_WOMEN]
    pair = men.where(male == 1, women.set_axis(SCOPA_SEX_MEN, axis=1)).where(male.notna())
    na = (pair == 9).any(axis=1)
    pair = pair.replace(9, 0)
    core_ok, pair_ok = core.notna().all(axis=1), pair.notna().all(axis=1)
    out = scopa[["PATNO", "EVENT_ID"]].copy()
    out["SCOPA_21"] = core.sum(axis=1).where(core_ok)
    out["SCOPA_PPMI"] = (core.sum(axis=1) + pair.sum(axis=1)).where(core_ok & pair_ok)
    out["scopa_na"] = na.astype(int).where(pair_ok)
    assert not out.duplicated(["PATNO", "EVENT_ID"]).any()
    return out


def load_dictionary():
    """Marker dictionary: variable, family, label and covariate set of every baseline marker."""
    return pd.concat([pd.read_csv(f) for f in DICTIONARY_FILES], ignore_index=True)


class Logger:
    """Print and keep messages; save() writes them to logs/<name>."""

    def __init__(self, name):
        self.path = LOG_DIR / name
        self.lines = []

    def __call__(self, msg=""):
        print(msg)
        self.lines.append(str(msg))

    def save(self):
        self.path.write_text("\n".join(self.lines) + "\n")
