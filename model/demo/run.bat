@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo ===================================================
echo     MNIST Dataset Converter (JPG to BMP)
echo ===================================================

:: Check for uv
echo [INFO] Checking for uv package manager...
set "UV_EXE="
where uv >nul 2>&1
if %errorlevel% equ 0 (
    echo [INFO] Found uv.
    set "UV_EXE=1"
) else (
    echo [INFO] uv not found. Installing uv...
    powershell -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if errorlevel 1 (
        echo [ERROR] Failed to install uv.
        pause
        exit /b 1
    )
    set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
)

:: Create virtual environment if missing
if not exist ".venv" (
    echo [INFO] Creating virtual environment with uv...
    uv venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

:: Activate and Ensure dependencies
echo [INFO] Ensuring dependencies...
uv pip install pillow
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)

:: Run the converter
echo [INFO] Starting conversion...
.venv\Scripts\python.exe convert_to_bmp.py
echo [INFO] Finished!
pause
