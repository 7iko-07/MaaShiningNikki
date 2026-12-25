@echo off
setlocal
cd /d "%~dp0" || exit /b 1
".venv\Scripts\python.exe" -B tools\build_local.py
if errorlevel 1 (
    echo Local build failed. See the error above.
    pause
    exit /b 1
)
exit /b 0
