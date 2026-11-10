#!/bin/bash
set -e

echo "1. Installing system dependencies..."
sudo apt update
sudo apt install -y \
  portaudio19-dev \
  python3-venv \
  playerctl \
  brightnessctl \
  gnome-screenshot \
  wl-clipboard \
  speech-dispatcher \
  libnotify-bin \
  libglib2.0-bin \
  procps

echo "2. Creating virtual environment..."
python3 -m venv venv
python -m venv myenv --system-site-packages

echo "3. Activating virtual environment & installing Python packages..."
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo "installing pyatspi2 and ponytail to control apps"
sudo apt install python3-pyatspi python3-gi gnome-ponytail-daemon python3-gnome-ponytail-daemon

echo "installing pyatspi2 and ponytail to control apps"
sudo apt install python3-pyatspi python3-gi gnome-ponytail-daemon python3-gnome-ponytail-daemon

echo "Setup complete!"
echo "  - Copy .env.example to .env and add your LLM API key."
echo "  - Run: python main.py          (voice mode)"
echo "  - Run: python main.py --text   (keyboard mode)"