#!/usr/bin/env bash
# Runs the pan-cancer pipeline in order.
#   Usage (from the project folder, venv active):  caffeinate -i bash run_all.sh
# Needs data/pancan/expression-matrix.tsv.bz2 and data/pancan/samples.tsv (see README.md).
# The panel sweep is the longest step. Keep the laptop plugged in and awake.
set -e
DATA=data/pancan
OUT=results_pancan
J=5

python src/prepare_pancan.py --dir $DATA                                   # builds the .npy cache + labels

# --- core experiments -------------------------------------------------------------------------
python src/panel_sweep.py        --data-dir $DATA --out $OUT --n-jobs $J    # ANOVA/L1 x 3 models x panel sizes
python src/error_analysis.py     --results $OUT --selector l1 --model logreg_l1 --k 50
python src/pair_panels.py        --data-dir $DATA --out $OUT --n-jobs $J --ks 5 20 50 100 200 500 \
                                 --pairs COAD,READ ESCA,STAD LUAD,LUSC KIRC,KIRP UCS,UCEC
python src/panel_fragility.py    --data-dir $DATA --out $OUT --n-jobs $J --ks 50
python src/stable_panel.py       --data-dir $DATA --out $OUT --n-jobs $J --ks 50
python src/shared_vs_specific.py --data-dir $DATA --out $OUT --n-jobs $J --budgets 50 100

# --- models, ceiling, scaling -----------------------------------------------------------------
python src/modern_models.py      --data-dir $DATA --out $OUT --ks 10 20 50 100        # MLP + TabPFN
python src/baselines.py          --data-dir $DATA --out $OUT --models linear_svm random_forest \
                                 --no-tune --top-var 2000 --n-jobs $J                 # ceiling: top-2000 genes
python src/scaling_check.py      --data-dir $DATA --out $OUT --tabpfn
python src/learned_selector.py   --data-dir $DATA --out $OUT --auto-lam --tag _auto   # stochastic gates vs ANOVA/L1

# --- uncertainty and stage ---------------------------------------------------------------------
python src/uncertainty.py        --data-dir $DATA --out $OUT --n-jobs $J              # calibration, conformal, abstention
python src/stage_analysis.py     --data-dir $DATA --out $OUT --n-jobs $J              # needs uncertainty.py first

# --- tumor vs normal (needs the two Toil files in data/toil/, downloaded by hand; see README) ---------
if [ -f data/toil/TcgaTargetGtex_rsem_gene_tpm.gz ] && [ -f data/toil/expression_matrix_metadata.tsv.gz ]; then
  python src/prepare_toil.py                                                           # TCGA tumor + matched normal only
  python src/tumor_vs_normal.py  --out $OUT --n-jobs $J                                # grouped CV, per cancer, stage I, leave-cancer-out
  python src/prepare_gtex.py                                                           # GTEx healthy donors, same pipeline
  python src/tvn_operating.py    --out $OUT --n-jobs $J                                # fixed-specificity thresholds + healthy-donor test
  python src/gtex_organ_validation.py --out $OUT --n-jobs $J                           # tissue-of-origin panels on healthy GTEx
  python src/assay_robustness.py --out $OUT --n-jobs $J                                # noise, dropout, quantization, offset on test rows
  python src/panel_biology.py    --out $OUT                                            # which genes, stability, symbols (needs annotation file for symbols)
else
  echo "skipping tumor-vs-normal: data/toil files not found"
fi

# --- figures and tables ------------------------------------------------------------------------
python src/make_figures.py       --res $OUT
