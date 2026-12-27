@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" scripts\run_dashboard.py --open
) else (
  python scripts\run_dashboard.py --open
)
if errorlevel 1 pause
