@echo off
setlocal
cd /d "%~dp0"
if not exist research\latent_ablation\runs mkdir research\latent_ablation\runs
>research\latent_ablation\runs\STOP_REQUESTED echo stop
echo Stop requested. Wait for current worker to exit; checkpoint retained.
