@echo off
REM Run script for Breast Cancer Detection Project (Windows)

echo ==========================================
echo Breast Cancer Detection - Stack Ensemble
echo ==========================================
echo.

REM Check if virtual environment exists
if not exist "venv\" (
    echo Creating virtual environment...
    python -m venv venv
    echo [✓] Virtual environment created
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Check if dependencies are installed
if not exist "venv\.installed" (
    echo.
    echo Installing dependencies...
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    type nul > venv\.installed
    echo [✓] Dependencies installed
)

echo.
echo Running breast cancer detection pipeline...
echo.

REM Run the main script
python main.py

echo.
echo ==========================================
echo Execution complete!
echo Check the 'results/' folder for outputs
echo ==========================================
pause
