@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
where.exe python.exe 2>nul | findstr.exe /i /v /c:"WindowsApps" >nul
if errorlevel 1 goto preview
for /f "delims=" %%A in ('where.exe python.exe 2^>nul ^| findstr.exe /i /v /c:"WindowsApps"') do (
  "%%A" -I -B -c "import sys;sys.exit(sys.version_info[:2] < (3,10))"
  if not errorlevel 1 (
    "%%A" -E -s -B -X utf8 "src\lab.py"
    if not errorlevel 1 exit /b 0
    goto preview
  )
)
:preview
start "" "preview.html"
