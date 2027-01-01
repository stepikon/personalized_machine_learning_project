@echo off
setlocal

REM ============================================================
REM EDIT THIS MODEL NAME if you use the OpenAI API.
REM Current OpenAI integrations use the Responses API.
REM ============================================================
set MODEL=gpt-6.2-astra

REM 0) Install additions once:
REM pip install openai matplotlib

REM 1) Score the already-frozen top-only descriptions.
python -m scripts.score_llm_descriptions ^
  --eval artifacts\feature_eval_items.jsonl ^
  --descriptions artifacts\llm_descriptions_top.jsonl ^
  --strategy top ^
  --model %MODEL% ^
  --out artifacts\predictions_llm_top.csv ^
  --resume

REM 2) Score the already-frozen stratified descriptions.
python -m scripts.score_llm_descriptions ^
  --eval artifacts\feature_eval_items.jsonl ^
  --descriptions artifacts\llm_descriptions_stratified.jsonl ^
  --strategy stratified ^
  --model %MODEL% ^
  --out artifacts\predictions_llm_stratified.csv ^
  --resume

REM 3) Simple majority-genre description baseline.
python -m scripts.score_majority_genre_baseline ^
  --interpretability artifacts\interpretability_k4_w512.csv ^
  --eval artifacts\feature_eval_items.jsonl ^
  --out artifacts\predictions_majority_genre.csv

REM 4) Aggregate metrics + paired statistical tests.
python -m scripts.summarize_llm_results ^
  --predictions artifacts\predictions_llm_top.csv ^
                artifacts\predictions_llm_stratified.csv ^
                artifacts\predictions_majority_genre.csv ^
  --out-dir artifacts\llm_eval

REM 5) Evaluate reconstruction/recommendation fidelity of all trained SAEs.
python -m scripts.evaluate_sae_sweep_fidelity ^
  --recommender artifacts\lightgcn.pt ^
  --data data\processed\interactions.csv ^
  --sae-glob "artifacts/sae_k*_w*.pt" ^
  --out artifacts\fidelity_sweep.csv

REM 6) Show that semantic information exists in the full representations.
python -m scripts.genre_probe ^
  --recommender artifacts\lightgcn.pt ^
  --sae artifacts\sae_k4_w512.pt ^
  --items data\processed\items.csv ^
  --out artifacts\genre_probe.csv

REM 7) Produce qualitative success/failure examples.
python -m scripts.make_qualitative_report ^
  --predictions artifacts\predictions_llm_top.csv ^
                artifacts\predictions_llm_stratified.csv ^
  --per-feature artifacts\llm_eval\per_feature_metrics.csv ^
  --out artifacts\llm_eval\qualitative_examples.md

REM 8) Produce a couple of final figures.
python -m scripts.make_final_plots ^
  --llm-per-feature artifacts\llm_eval\per_feature_metrics.csv ^
  --fidelity artifacts\fidelity_sweep.csv ^
  --out-dir artifacts\figures

echo.
echo Finished. Inspect artifacts\llm_eval, artifacts\fidelity_sweep.csv,
echo artifacts\genre_probe.csv, and artifacts\figures.
endlocal
