@echo off
setlocal
cd /d "%~dp0"
echo Softmax / FP32 / 1024 x 1024 / repair - standard - standard - repair
echo Runs upstream code under WSL2 Ubuntu. May download several GB. Allow 20+ GiB free.
echo No system driver updates. Check your power supply and close games first.
choice /c YN /n /m "Prepare both environments and run on this PC? [Y/N] "
if errorlevel 2 exit /b
if not errorlevel 1 exit /b
wsl.exe -d Ubuntu -- python3 -B -X utf8 ./lab.py --compare
if errorlevel 1 echo Not all 4 runs passed. For diagnostics open FlagOS-Online.cmd.
pause
exit /b
