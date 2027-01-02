@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto check
py -3.12 -m venv .venv
if errorlevel 1 python -m venv .venv
if not exist "%PY%" exit /b 1
:check
"%PY%" -c "import numpy,torch" >nul 2>&1
if not errorlevel 1 goto ready
"%PY%" -m pip install "numpy>=1.24" || exit /b 1
set "CHANNEL=cpu"
nvidia-smi -L >nul 2>&1
if not errorlevel 1 set "CHANNEL=cu128"
if /I "%~1"=="cuda" set "CHANNEL=cu128"
if /I "%~1"=="cpu" set "CHANNEL=cpu"
"%PY%" -m pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/%CHANNEL% || exit /b 1
:ready
"%PY%" -c "import numpy,torch; print('NumPy',numpy.__version__,'PyTorch',torch.__version__,'CUDA available',torch.cuda.is_available())" || exit /b 1
if /I "%~2"=="env-only" exit /b 0
call scripts\run_b24_large.cmd --smoke
exit /b %errorlevel%
