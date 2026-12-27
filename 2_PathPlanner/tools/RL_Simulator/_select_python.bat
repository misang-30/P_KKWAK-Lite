@echo off
set "LED_PY=%~dp0.venv\Scripts\python.exe"
if exist "%LED_PY%" exit /b 0
echo Project Python environment is missing. Run setup_windows_gpu.bat first.
exit /b 1
