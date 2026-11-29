# Multimodal markers of the diffuse-malignant subtype of Parkinson's disease

Analysis code for **"Multimodal Markers of the Diffuse-malignant Subtype of Parkinson's disease"**, a cohort study in the Parkinson's Precision Medicine Initiative (PPMI).

We assign each participant a subtype (diffuse-malignant, intermediate, or mild motor-predominant) in every disease year from 1 to 10 after diagnosis, using disease-duration-specific thresholds. We then test which baseline markers are associated with the diffuse-malignant subtype (DM-PD) across these years: DaT binding, CAT12 gray matter volumes including Ch4, FreeSurfer cortical thickness, and CSF α-synuclein seed amplification. Models are generalized estimating equations with one record per participant-year.

## Data

No PPMI data are in this repository. Access requires approval from PPMI ([www.ppmi-info.org](https://www.ppmi-info.org/)) and acceptance of the PPMI Data Use Agreement.

The code reads:

- the PPMI study data tables of the 12 November 2026 download, with their original file names;
- a merged visit-level file built from the same tables (one row per participant and visit, with disease duration, MDS-UPDRS totals and items in the off or untreated state, RBDSQ, SCOPA-AUT and MoCA totals, fluid markers and genotypes);
- the reference cohort of the subtype thresholds (Negida et al., Mov Disord Clin Pract 2026): the participant IDs of its 1,030 participants with idiopathic PD and the merged file and raw tables of the 22 April 2026 freeze;
- CAT12 ROI volumes and FLAIR lesion volumes computed from the PPMI images, and the scan date of each T1 session;
- the PPMI Curated Data Cut (only for the SCOPA-AUT scoring check);
- the fsaverage surface with the aparc annotation, and the CAT12 neuromorphometrics and Julich-Brain atlases (figures only).

Set these locations in `config.py`, or put the same names in a `config_local.py` next to it (not tracked by git).

`reference/` holds the published reference values of the threshold study (year-specific means, SDs and percentiles, and the year 1 to 5 cutoffs). They are aggregate values, used to check that the thresholds are reproduced.

## Run

Run from the repository root.

```
pip install -r requirements.txt
bash run_all.sh
```

| Script | What it does |
|---|---|
| `01_cohort.py` | Analysis population: enrolled PPMI participants with PD and a baseline visit; participant flow |
| `02_baseline_markers.py` | DaT SBR, FreeSurfer thickness and total gray matter, nigral DTI, CSF and plasma markers, CSF SAA, genetics |
| `03_imaging_markers.py` | CAT12 total and regional gray matter volumes and Ch4; FLAIR white matter hyperintensities |
| `04_subtypes.py` | Thresholds by disease year; subtype in each disease year; baseline, year-5 and year-10 subtypes |
| `05_analysis_frame.py` | Marker transformations; Table 1; subtype stability; participants with and without follow-up |
| `06_models_by_year.py` | GEE models across disease years 1 to 10 (primary and secondary families), year-specific models, sensitivity analyses, other markers, FreeSurfer check |
| `07_subtype_agreement.py` | Cohen's kappa, baseline vs year 5, with bootstrap CI |
| `08` to `12` | Figures 1 to 3 and Supplementary Figures 1 and 2 |
| `13_check_scopa_scoring.py` | SCOPA-AUT totals compared with PPMI's own totals |

The subtype step stops if the published reference values are not reproduced.

## Outputs

Everything is written to `outputs/` (not tracked):

- `outputs/tables/`: participant flow, reference thresholds, Table 1, subtype stability, follow-up comparison, transformations, and the model tables (`byyear_primary.csv`, `byyear_secondary.csv`, `byyear_yearly.csv`, `byyear_sensitivity.csv`, `byyear_descriptive.csv`, `byyear_freesurfer_check.csv`);
- `outputs/figures/`: Figures 1 to 3 and Supplementary Figures 1 and 2 (PNG and PDF);
- `outputs/logs/`: one log per script;
- `outputs/data/`: participant-level derived files. These contain PPMI data and must not be shared.

## Software

Python 3.13 with the package versions in `requirements.txt`.

## Citation

[citation after publication]

## License

This code is provided for research reproducibility. PPMI data are subject to the PPMI Data Use Agreement.
