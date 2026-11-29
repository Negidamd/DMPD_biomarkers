#!/usr/bin/env bash
# Runs the whole analysis in order. Set the input paths in config.py (or config_local.py) first.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"

for s in 01_cohort 02_baseline_markers 03_imaging_markers 04_subtypes 05_analysis_frame 06_models_by_year \
         07_subtype_agreement 08_figure1_transitions 09_figure2_by_year 10_figure3_thickness_map \
         11_suppfig1_volume_map 12_suppfig2_yearly_ors 13_check_scopa_scoring; do
    echo "== $s"
    "$PY" "src/$s.py"
done
