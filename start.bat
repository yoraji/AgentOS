@echo off
rem Starts AgentOS (API, web UI and agents) and opens it in the browser. Ctrl+C stops it.
cd /d "%~dp0"
if not exist ".venv-win\Scripts\python.exe" (
    echo Missing .venv-win. Create it with:
    echo   py -m venv .venv-win
    echo   .venv-win\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)
".venv-win\Scripts\python.exe" -m app.cli --control-center %*
if errorlevel 1 pause
