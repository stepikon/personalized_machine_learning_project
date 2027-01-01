@echo off
setlocal
pushd "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto :fail
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :fail
echo Setup complete. Install Ollama and pull your two chosen models before running the experiment.
popd
exit /b 0
:fail
echo Setup failed. Check the error above and your Python installation.
popd
exit /b 1
