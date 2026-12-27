@echo off
cd /d "%~dp0"
python "tools/RL_Simulator/simulator.py" %*
