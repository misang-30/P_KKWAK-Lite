@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_select_python.bat"
if errorlevel 1 goto :error
set "LED_MODEL=artifacts\collect_all_run\best.pt"
if not "%~1"=="" set "LED_MODEL=%~1"
if not exist "%LED_MODEL%" goto :model_missing
"%LED_PY%" simulator_gui.py --device cuda --model "%LED_MODEL%"
if errorlevel 1 goto :error
exit /b 0
:model_missing
echo No trained model exists yet. Run train_gpu_tuned.bat or train_gpu.bat first.
:error
pause
exit /b 1
