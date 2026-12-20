#!/usr/bin/env bash
# Extension experiments (results_extra/). Run after run_all.sh; does not touch results_pancan.
#   Usage (project folder, venv active):  caffeinate -i bash run_extra.sh
# Multi-seed runs are in run_seeds.sh (about 10 min per seed).
set -e
DATA=data/pancan
OUT=results_extra
J=5

python src/merge_coadread.py   --results results_pancan --out $OUT                       # seconds, no retraining
python src/cross_site_cv.py    --data-dir $DATA --out $OUT --n-jobs $J --ks 10 20 50 100  # about 10 min
python src/elastic_net_panel.py --data-dir $DATA --out $OUT --n-jobs $J                   # about 15 min
python src/assay_design.py     --prep data/toil_prepared --out $OUT --n-jobs $J           # about 1 min

# Cost curve from the frozen panel sweep (no retraining)
python src/cost_curve.py --results results_pancan --reference 0.9619 --extra-genes 10 --out results_extra

# Second external cohort (CPTAC-3 via the GDC API). The first two steps need internet and take about 30 minutes:
#   python src/cptac_probe.py
#   python src/cptac_build.py
python src/cptac_eval.py --data-dir data/pancan --cptac data/cptac --out results_extra --n-jobs 5
python src/cptac_diag.py --data-dir data/pancan --cptac data/cptac --out results_extra --n-jobs 5
python src/cptac_robust.py --data-dir data/pancan --cptac data/cptac --out results_extra --n-jobs 5
python src/cptac_adapt.py --data-dir data/pancan --cptac data/cptac --out results_extra --n-jobs 5
python src/baseline_perclass.py --data-dir data/pancan --out results_extra --n-jobs 5
python src/cptac_size_control.py --data-dir data/pancan --cptac data/cptac --out results_extra --n-jobs 5
python src/cptac_shift_genes.py --data-dir data/pancan --cptac data/cptac --out results_extra
python src/cptac_replication_genes.py --data-dir data/pancan --cptac data/cptac --out results_extra
python src/cptac_selection_control.py --data-dir data/pancan --cptac data/cptac --out results_extra --reps 10
python src/cptac_moderated_selector.py --data-dir data/pancan --cptac data/cptac --out results_extra --n-jobs 5
python src/headline_numbers.py --results results_pancan --extra results_extra
