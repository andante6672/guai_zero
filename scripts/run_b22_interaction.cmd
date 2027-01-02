@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
set "PYTHONPATH=%CD%\src;%CD%"
set "PYTHONUTF8=1"
".venv\Scripts\python.exe" -X utf8 -u -m benchmarks.training.action_control --interaction %*
exit /b %errorlevel%
