#!/usr/bin/env bash
set -e

for K in 4 8 16 32; do
  for W in 256 512 1024; do
    SAE="artifacts/sae_k${K}_w${W}.pt"
    RES="artifacts/interpretability_k${K}_w${W}.csv"

    python scripts/train_sae.py \
      --width "$W" --k "$K" --out "$SAE"

    python scripts/run_interpretability_experiment.py \
      --sae "$SAE" --topk 20 --out "$RES"
  done
done

python scripts/summarize_results.py \
  --results artifacts/interpretability_k*_w*.csv \
  --out artifacts/sae_sweep_summary.csv
