@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_select_python.bat"
if errorlevel 1 goto :setup
"%LED_PY%" -m scripts.benchmark_gpu %*
pause
exit /b
:setup
echo Run setup_windows_gpu.bat first.
pause
exit /b 1
