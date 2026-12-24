@echo off
setlocal
cd /d "%~dp0"
echo Windows CUDA data transfer check only - NOT a FlagGems benchmark.
echo No web downloads. Creates two temporary test environments. Allow 1 GB free.
python -B -X utf8 smoke.py
if errorlevel 1 echo Check Windows CPython with pip and venv, NVIDIA driver, and free space.
pause
exit /b
