@echo off
cd /d "%~dp0"
if /I "%~1"=="--cli" (
    chcp 65001 >nul
    ".venv\Scripts\python.exe" scripts\live_health.py
    echo.
    pause
    exit /b %ERRORLEVEL%
)
start "" ".venv\Scripts\pythonw.exe" "scripts\live_health_gui.py"
