#!/bin/bash

echo "1. Installing system dependencies..."
sudo apt update
sudo apt install -y portaudio19-dev python3-venv

echo "2. Creating virtual environment..."
python3 -m venv venv

echo "3. Activating virtual environment & installing Python packages..."
source venv/bin/activate
pip install -r requirements.txt

echo "Setup complete! Now you can run the assistant."