#!/usr/bin/env bash
# Extra CV seeds for the panel sweep (answers the single-seed caveat). Does not touch results_pancan.
#   Usage (project folder, venv active):  caffeinate -i bash run_seeds.sh 2>&1 | tee run_seeds.log
# Each seed is about 7 minutes with panel sizes 10 20 50 100.
set -e
DATA=data/pancan
OUT=results_extra/seeds
J=5
mkdir -p $OUT
for S in 1 2 3 4; do
  python src/panel_sweep.py --data-dir $DATA --out $OUT --n-jobs $J --seed $S --ks 10 20 50 100 --tag _seed$S
done
python src/seed_summary.py --base results_pancan --seeds-dir $OUT --out results_extra
