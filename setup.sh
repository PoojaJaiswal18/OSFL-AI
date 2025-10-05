#!/bin/bash

# One-Shot Federated Learning Setup Script
# This script sets up the environment and downloads necessary data

echo "================================================"
echo "One-Shot Federated Learning - Setup Script"
echo "================================================"

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo ""
echo "Installing required packages..."
pip install -r requirements.txt

# Create necessary directories
echo ""
echo "Creating project directories..."
mkdir -p data
mkdir -p logs
mkdir -p checkpoints
mkdir -p results

# Create __init__.py files
echo "Creating __init__.py files..."
touch common/__init__.py
touch server/__init__.py
touch client/__init__.py

# Download CIFAR-10 dataset (will be done automatically by PyTorch)
echo ""
echo "CIFAR-10 dataset will be downloaded automatically on first run"

echo ""
echo "================================================"
echo "Setup completed successfully!"
echo "================================================"
echo ""
echo "Next steps:"
echo "1. Activate the virtual environment:"
echo "   source venv/bin/activate"
echo ""
echo "2. Review and modify configs/config.yaml if needed"
echo ""
echo "3. Run the server on one device:"
echo "   python server/run_server.py"
echo ""
echo "4. Run clients on other devices (in separate terminals):"
echo "   python client/run_client.py --client-id 0"
echo "   python client/run_client.py --client-id 1"
echo ""
echo "================================================"