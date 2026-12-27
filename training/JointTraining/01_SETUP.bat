@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 exit /b 1
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
"%PY%" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 exit /b 1
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
"%PY%" -c "import torch,mujoco,mujoco_warp,warp; print(torch.__version__); assert torch.cuda.is_available(), 'NVIDIA CUDA not available'; print(torch.cuda.get_device_name(0))"
if errorlevel 1 exit /b 1
call 02_CHECK.bat
exit /b %ERRORLEVEL%
