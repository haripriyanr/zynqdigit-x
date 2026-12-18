@echo off
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

echo ===================================================
echo     ZynqDigit-X Pipeline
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
        echo [ERROR] Failed to install uv. Please install manually.
        pause
        exit /b 1
    )
    :: Try to find uv after local installation (usually in %USERPROFILE%\.cargo\bin)
    set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
    where uv >nul 2>&1
    if %errorlevel% equ 0 (
        set "UV_EXE=1"
    ) else (
        echo [ERROR] uv installed but not in PATH. Please restart terminal.
        pause
        exit /b 1
    )
)

:: Create virtual environment
if not exist ".venv" (
    echo [INFO] Creating virtual environment with uv...
    uv venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

:: Activate venv
echo [INFO] Activating virtual environment...
call .venv\Scripts\activate.bat
if errorlevel 1 (
    echo [ERROR] Failed to activate virtual environment.
    pause
    exit /b 1
)

:: Install dependencies
echo [INFO] Installing requirements...
uv pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install requirements.
    pause
    exit /b 1
)

:: Detect and install PyTorch backend
echo [INFO] Detecting and installing PyTorch backend...
python "%SCRIPT_DIR%src\torch_installer.py"
if errorlevel 1 (
    echo [ERROR] PyTorch installation failed.
    pause
    exit /b 1
)

:MENU
echo.
echo ===================================================
echo                     MAIN MENU
echo ===================================================
echo   1. Train Model (Trains and saves to ZynqDigit-X.pth)
echo   2. Test Model  (Runs inference using saved .pth)
echo   3. Export Model(Exports .pth to C headers for HLS)
echo   4. Exit
echo ===================================================
set /p user_choice="Enter your choice (1-4): "

if "%user_choice%"=="1" (
    echo.
    echo [INFO] Starting Training...
    python "%SCRIPT_DIR%src\main.py" --mode train
    goto MENU
)
if "%user_choice%"=="2" (
    echo.
    echo [INFO] Starting Testing...
    python "%SCRIPT_DIR%src\main.py" --mode test
    goto MENU
)
if "%user_choice%"=="3" (
    echo.
    echo [INFO] Starting Export...
    python "%SCRIPT_DIR%src\main.py" --mode export
    goto MENU
)
if "%user_choice%"=="4" (
    echo [INFO] Exiting...
    exit /b 0
)

echo [ERROR] Invalid choice. Please try again.
goto MENU
