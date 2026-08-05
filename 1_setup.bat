@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo Course RAG - First-time setup
echo ============================================

where py >nul 2>nul
if errorlevel 1 (
    echo Python launcher was not found.
    echo Install Python 3.11 from https://www.python.org/downloads/
    echo During installation, enable "Add Python to PATH".
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating the virtual environment...
    py -3.11 -m venv .venv
    if errorlevel 1 (
        echo Could not create the virtual environment.
        pause
        exit /b 1
    )
)

call ".venv\Scripts\activate.bat"

echo Updating pip...
python -m pip install --upgrade pip

echo Installing project packages...
pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo Installation failed. Review the error above.
    pause
    exit /b 1
)

echo.
echo Setup completed successfully.
echo Now double-click 2_run_app.bat
pause
