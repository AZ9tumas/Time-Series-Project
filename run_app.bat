@echo off
REM Quick start script for Streamlit app

echo.
echo ========================================
echo Stock Price Prediction AI - Quick Start
echo ========================================
echo.

if exist venv (
    echo Activating virtual environment...
    call venv\Scripts\activate.bat
) else (
    echo Warning: Virtual environment not found
    echo Creating new virtual environment...
    python -m venv venv
    call venv\Scripts\activate.bat
)

echo.
echo Installing dependencies...
pip install -r requirements.txt

echo.
echo ========================================
echo Starting Streamlit Application...
echo ========================================
echo.
echo Open browser at: http://localhost:8501
echo.

streamlit run app.py

pause
