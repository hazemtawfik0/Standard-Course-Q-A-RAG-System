@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The virtual environment does not exist.
    echo Run 1_setup.bat first.
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"

echo Starting the Course Q&A RAG web app...
echo Keep this window open while using the app.
echo.

streamlit run app.py

pause
