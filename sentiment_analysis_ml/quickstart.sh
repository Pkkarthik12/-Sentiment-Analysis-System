#!/bin/bash
# Quick start script for sentiment analysis ML project

set -e

echo "=========================================="
echo "Sentiment Analysis ML - Quick Start"
echo "=========================================="
echo ""

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python_version"

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "📦 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📥 Installing dependencies..."
pip install -q -r requirements.txt

echo ""
echo "=========================================="
echo "Installation Complete!"
echo "=========================================="
echo ""
echo "Quick Start Commands:"
echo ""
echo "1. Create sample data and train model:"
echo "   python scripts/train.py --sample --model logistic_regression"
echo ""
echo "2. Make a prediction:"
echo "   python scripts/predict.py --model models/model_logistic_regression_*.pkl --text 'This is great!'"
echo ""
echo "3. Interactive prediction:"
echo "   python scripts/predict.py --model models/model_logistic_regression_*.pkl --interactive"
echo ""
echo "4. Run tests:"
echo "   pytest tests/ -v"
echo ""
echo "For more information, see README.md"
echo ""
