@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" scripts\deploy_lab.py %*
  goto done
)
py -3.12 -V >nul 2>&1
if not errorlevel 1 (
  py -3.12 scripts\deploy_lab.py %*
  goto done
)
py -3.13 -V >nul 2>&1
if not errorlevel 1 (
  py -3.13 scripts\deploy_lab.py %*
  goto done
)
python -c "import sys;sys.exit(sys.version_info[:2] not in [(3,12),(3,13)])" >nul 2>&1
if not errorlevel 1 (
  python scripts\deploy_lab.py %*
  goto done
)
where uv >nul 2>&1
if not errorlevel 1 (
  uv run --no-project --python 3.12 scripts\deploy_lab.py %*
  goto done
)
echo Install 64-bit Python 3.12 or 3.13, or install uv. See README.md.
pause
exit /b 1
:done
if errorlevel 1 (
  pause
  exit /b 1
)
exit /b 0
