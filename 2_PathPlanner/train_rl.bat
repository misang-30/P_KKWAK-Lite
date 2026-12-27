@echo off
cd /d "%~dp0"
python "tools/RL_Simulator/train.py" %*
