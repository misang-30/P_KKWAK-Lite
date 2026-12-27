@echo off
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (echo Run 01_SETUP.bat first. & exit /b 1)
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONDONTWRITEBYTECODE=1"
"%PY%" -B -u research\latent_ablation\run.py smoke --variant D --mode joint --train-only
exit /b %ERRORLEVEL%
