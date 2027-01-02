@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
set "PYTHONPATH=%CD%\src;%CD%"
set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment missing. Run scripts\setup_b24.cmd first.
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -u -m benchmarks.training.large_policy %*
exit /b %errorlevel%
