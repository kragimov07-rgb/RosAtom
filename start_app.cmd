@echo off
setlocal
cd /d "%~dp0"
if exist "runtime\pythonw.exe" (
  if "%~1"=="" if exist "demo\review.json" (
    start "" "runtime\pythonw.exe" "section_app.py" "demo\review.json"
    exit /b
  )
  start "" "runtime\pythonw.exe" "section_app.py" %*
  exit /b
)
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" section_app.py %*
) else (
  set "PYTHONPATH=%~dp0.deps"
  python section_app.py %*
)
if errorlevel 1 pause
