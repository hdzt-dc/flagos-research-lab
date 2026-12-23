@echo off
cd /d "%~dp0"
wsl.exe -d Ubuntu -- python3 ./lab.py
if errorlevel 1 pause
