"""Input locations.

Edit the paths below, or put the same names in config_local.py next to this file (ignored by git) or in any
Python file named by the environment variable DMPD_CONFIG. Values there override the ones here.
"""
import os
import runpy
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent

# PPMI study data tables (download of 12 November 2026). File names end in _<RAW_SUFFIX>.csv.
PPMI_RAW_DIR = Path("path/to/PPMI/study_data_tables")
RAW_SUFFIX = "12Nov2026"
DATA_FREEZE = "2026-11-12"

# Merged visit-level file built from the same download (one row per participant and visit).
PPMI_MASTER = Path("path/to/PPMI/PPMI_Master_Merged.csv")

# Reference cohort of the subtype thresholds (Negida et al., Mov Disord Clin Pract 2026): a CSV with the PATNO of
# its participants, and the merged file and raw tables of the 22 April 2026 data freeze.
REFERENCE_IDS = Path("path/to/reference_cohort.csv")
REFERENCE_MASTER = Path("path/to/PPMI_April2026/PPMI_Master_Merged.csv")
REFERENCE_RAW_DIR = Path("path/to/PPMI_April2026/study_data_tables")
REFERENCE_RAW_SUFFIX = "22Apr2026"

# CAT12 segmentation of the PPMI T1 scans (ROI volume tables, scanner table, TIV) and the session map of the
# BIDS conversion, which holds the scan date of each session.
CAT12_DIR = Path("path/to/CAT12/PPMI")
T1_SESSION_MAP = Path("path/to/PPMI_T1_BIDS/t1_session_map.tsv")

# FLAIR white matter hyperintensity volumes (LST-LPA) and their visual quality control.
WMH_FILE = Path("path/to/PPMI_WMH_LST.csv")
WMH_QC_FILE = Path("path/to/PPMI_WMH_visual_QC_flags.csv")

# PPMI Curated Data Cut, used only by the SCOPA-AUT scoring check.
CURATED_DATA_CUT = Path("path/to/PPMI_Curated_Data_Cut_Public.xlsx")

# Atlases: fsaverage_aparc/fsaverage (aparc annotation, inflated surface, sulc), cat12_neuromorphometrics
# (neuromorphometrics.nii.gz and .csv from CAT12) and julichbrain.nii (CAT12 Julich-Brain map).
ATLAS_DIR = Path("path/to/brain-atlases")

OUTPUT_DIR = REPO_DIR / "outputs"

for _override in (REPO_DIR / "config_local.py", os.environ.get("DMPD_CONFIG")):
    if _override and Path(_override).exists():
        globals().update({k: v for k, v in runpy.run_path(str(_override)).items() if k.isupper()})
