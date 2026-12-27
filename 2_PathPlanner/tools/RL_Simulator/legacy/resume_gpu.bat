@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_select_python.bat"
if errorlevel 1 goto :error
if "%~1"=="" goto :usage
set "LED_EXTRA_STEPS=10000000"
if not "%~2"=="" set "LED_EXTRA_STEPS=%~2"
set "LED_OUTPUT_DIR=artifacts\resume_01"
if not "%~3"=="" set "LED_OUTPUT_DIR=%~3"
"%LED_PY%" -m scripts.train_ppo_gpu --resume "%~1" --timesteps "%LED_EXTRA_STEPS%" --output-dir "%LED_OUTPUT_DIR%" --no-curriculum
if errorlevel 1 goto :error
echo Completed. Model folder: %LED_OUTPUT_DIR%
pause
exit /b 0
:usage
echo Usage: resume_gpu.bat checkpoint.pt [additional_steps] [new_output_folder]
echo Default additional_steps: 10000000. Existing result folders are never overwritten.
:error
pause
exit /b 1
