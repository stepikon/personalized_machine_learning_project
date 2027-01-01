@echo off
setlocal

for %%K in (4 8 16 32) do (
    for %%W in (256 512 1024) do (
        echo Training K=%%K width=%%W

        python -m scripts.train_sae ^
            --width %%W ^
            --k %%K ^
            --out artifacts\sae_k%%K_w%%W.pt

        python -m scripts.run_interpretability_experiment ^
            --sae artifacts\sae_k%%K_w%%W.pt ^
            --topk 20 ^
            --out artifacts\interpretability_k%%K_w%%W.csv
    )
)

python -m scripts.summarize_results ^
    --results artifacts\interpretability_k4_w256.csv ^
              artifacts\interpretability_k4_w512.csv ^
              artifacts\interpretability_k4_w1024.csv ^
              artifacts\interpretability_k8_w256.csv ^
              artifacts\interpretability_k8_w512.csv ^
              artifacts\interpretability_k8_w1024.csv ^
              artifacts\interpretability_k16_w256.csv ^
              artifacts\interpretability_k16_w512.csv ^
              artifacts\interpretability_k16_w1024.csv ^
              artifacts\interpretability_k32_w256.csv ^
              artifacts\interpretability_k32_w512.csv ^
              artifacts\interpretability_k32_w1024.csv ^
    --out artifacts\sae_sweep_summary.csv

endlocal