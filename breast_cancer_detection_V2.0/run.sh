#!/bin/bash
# Run script for Breast Cancer Detection Project

echo "=========================================="
echo "Breast Cancer Detection - Stack Ensemble"
echo "=========================================="
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Check if dependencies are installed
if [ ! -f "venv/.installed" ]; then
    echo ""
    echo "Installing dependencies..."
    pip install --upgrade pip
    pip install -r requirements.txt
    touch venv/.installed
    echo "✓ Dependencies installed"
fi

echo ""
echo "Running breast cancer detection pipeline..."
echo ""

# Run the main script
python3 main.py

echo ""
echo "=========================================="
echo "Execution complete!"
echo "Check the 'results/' folder for outputs"
echo "=========================================="
