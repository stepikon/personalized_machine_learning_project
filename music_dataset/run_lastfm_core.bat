@echo off
setlocal

REM ============================================================
REM Last.fm-2K replication of the MovieLens SAE experiment.
REM Run this from the PROJECT ROOT in Windows CMD.
REM ============================================================

REM 1) Download and prepare Last.fm
python -m scripts.download_lastfm_2k --out-dir data\raw\lastfm-2k
if errorlevel 1 exit /b 1

python -m scripts.prepare_lastfm ^
  --raw-dir data\raw\lastfm-2k ^
  --out-dir data\processed_lastfm ^
  --top-tags 512 ^
  --max-tags-per-item 10 ^
  --seed 42
if errorlevel 1 exit /b 1

REM 2) Train a fresh LightGCN for Last.fm
python -m scripts.train_lightgcn ^
  --data data\processed_lastfm\interactions.csv ^
  --out artifacts_lastfm\lightgcn.pt ^
  --dim 64 ^
  --layers 3 ^
  --epochs 80
if errorlevel 1 exit /b 1

REM 3) Full SAE sweep + metadata interpretability
for %%K in (4 8 16 32) do (
  for %%W in (256 512 1024) do (
    echo ============================================================
    echo Training Last.fm SAE K=%%K W=%%W
    echo ============================================================

    python -m scripts.train_sae ^
      --recommender artifacts_lastfm\lightgcn.pt ^
      --width %%W ^
      --k %%K ^
      --out artifacts_lastfm\sae_k%%K_w%%W.pt
    if errorlevel 1 exit /b 1

    python -m scripts.run_interpretability_experiment ^
      --recommender artifacts_lastfm\lightgcn.pt ^
      --sae artifacts_lastfm\sae_k%%K_w%%W.pt ^
      --items data\processed_lastfm\items.csv ^
      --topk 20 ^
      --out artifacts_lastfm\interpretability_k%%K_w%%W.csv
    if errorlevel 1 exit /b 1
  )
)

REM 4) Fidelity sweep (requires evaluate_sae_sweep_fidelity.py in scripts)
python -m scripts.evaluate_sae_sweep_fidelity ^
  --recommender artifacts_lastfm\lightgcn.pt ^
  --data data\processed_lastfm\interactions.csv ^
  --sae-glob "artifacts_lastfm\sae_k*_w*.pt" ^
  --out artifacts_lastfm\fidelity_sweep.csv ^
  --rank-k 20

REM 5) Full-representation metadata/tag probe, using the same representative
REM    model choice as the MovieLens analysis. You may change this after
REM    inspecting the Last.fm sweep.
python -m scripts.genre_probe ^
  --recommender artifacts_lastfm\lightgcn.pt ^
  --sae artifacts_lastfm\sae_k4_w512.pt ^
  --items data\processed_lastfm\items.csv ^
  --out artifacts_lastfm\tag_probe.csv

echo.
echo Finished Last.fm core replication.
echo Results are in artifacts_lastfm\
endlocal
