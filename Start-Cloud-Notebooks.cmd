@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating the local Python environment...
    py -3 -m venv .venv
    if errorlevel 1 (
        echo Python 3.11 or newer is required. Install it from https://www.python.org/downloads/ and try again.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -c "import sys; assert sys.version_info >= (3, 11); import fastapi, httpx, pydantic, uvicorn" >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies. This may take a few minutes on first launch...
    ".venv\Scripts\python.exe" -m ensurepip --upgrade
    ".venv\Scripts\python.exe" -m pip install -e .
    if errorlevel 1 (
        echo Dependency installation failed. Check your Python version and internet connection.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -m src.launcher
if errorlevel 1 pause
