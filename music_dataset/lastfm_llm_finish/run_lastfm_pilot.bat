@echo off
call "%~dp0run_lastfm_llm.bat" "%~1" "%~2" pilot "%~3" "%~4"
exit /b %errorlevel%
