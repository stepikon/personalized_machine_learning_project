#!/usr/bin/env bash
set -e

python scripts/download_movielens_1m.py
python scripts/prepare_movielens.py

python scripts/train_lightgcn.py \
  --dim 64 --layers 3 --epochs 80

python scripts/train_sae.py \
  --width 512 --k 8 \
  --out artifacts/sae_k8_w512.pt

python scripts/evaluate_reconstruction_recsys.py \
  --sae artifacts/sae_k8_w512.pt

python scripts/run_interpretability_experiment.py \
  --sae artifacts/sae_k8_w512.pt \
  --topk 20 \
  --out artifacts/interpretability_k8_w512.csv

python scripts/show_top_features.py \
  --results artifacts/interpretability_k8_w512.csv \
  --metric average_precision
