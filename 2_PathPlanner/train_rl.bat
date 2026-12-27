@echo off
cd /d "%~dp0"
python "../training/PathPlanner/train.py" %*
