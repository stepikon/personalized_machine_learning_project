@echo off
setlocal
pushd "%~dp0"
set "GEN=%~1"
set "JUDGE=%~2"
set "MODE=%~3"
set "BATCH=%~4"
set "CTX=%~5"
if not defined GEN set "GEN=qwen2.5:7b"
if not defined JUDGE set "JUDGE=llama3.1:8b"
if not defined MODE set "MODE=final"
if not defined BATCH set "BATCH=30"
if not defined CTX set "CTX=4096"
set "PILOT="
if /I "%MODE%"=="pilot" set "PILOT=--pilot"
if /I not "%MODE%"=="pilot" if /I not "%MODE%"=="final" goto :fail
set "OUT=runs\%MODE%"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Run setup_lastfm_llm.bat first.
    goto :fail
)
"%PY%" lastfm_llm.py prepare --run-dir "%OUT%" %PILOT%
if errorlevel 1 goto :fail
"%PY%" lastfm_llm.py generate --run-dir "%OUT%" --model "%GEN%" --num-ctx %CTX%
if errorlevel 1 goto :fail
"%PY%" lastfm_llm.py score --run-dir "%OUT%" --model "%JUDGE%" --batch-size %BATCH% --num-ctx %CTX%
if errorlevel 1 goto :fail
"%PY%" lastfm_llm.py analyze --run-dir "%OUT%"
if errorlevel 1 goto :fail
echo Done! See %OUT% for results.
popd
exit /b 0
:fail
echo Stopped. Fix the issue above and rerun the same command with the same options to resume.
popd
exit /b 1
