@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
call scripts\setup_b24.cmd cuda env-only
if errorlevel 1 exit /b 1
call scripts\run_b25.cmd --device cuda --matrix %*
exit /b %errorlevel%
