@echo off
title AMD AI Story Processing Pipeline
cls

echo ===================================================
echo   LAUNCHING AMD ACCELERATED NARRATIVE AI ENGINE   
echo ===================================================
echo.

:: 1. Navigate directly to your core project directory
cd /d "C:\Users\Josh\Documents\crawling-data"

:: 2. Mount your Python 3.12 virtual environment layers safely
echo [1/3] Activating Python 3.12 Virtual Environment (amdenv)...
call amdenv\Scripts\activate.bat
if %errorlevel% neq 0 (
    echo [ERROR] Failed to activate virtual environment. Exiting.
    pause
    exit /b
)
echo.

:: 3. Execute the data cleaning and scraping scripts pipeline
echo [2/3] Executing Web Scraper and Content Cleaner (main.py)...
python install_requirements.py
python main.py
if %errorlevel% neq 0 (
    echo [ERROR] main.py pipeline tracking failed. Exiting.
    pause
    exit /b
)
echo.

:: 4. Kick off your custom DirectML hardware-accelerated training engine
echo [3/3] Launching DirectML GPU Generative Training Engine (train_generative_ai.py)...
python train_generative_ai.py
if %errorlevel% neq 0 (
    echo [ERROR] Deep learning training cycle crashed out.
    pause
    exit /b
)

echo.
echo ===================================================
echo   ALL OPERATIONS COMPLETED NATIVELY SUCCESSFULLY   
echo ===================================================
pause
