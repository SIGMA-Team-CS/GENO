# Geno

AI Assistant for Linux — control your desktop with your voice.

## Features
- Wake-word listening ("Hey Geno") with continuous speech recognition (Vosk, offline).
- Noise reduction from a short room-noise sample.
- Agent & intent parsing built on **LangChain** (`ChatOpenAI` + `@tool` desktop tools) over any OpenAI or OpenRouter-compatible LLM API, with offline keyword fallback.
- Confirmation before destructive actions (close app, volume, brightness, lock, suspend, …).
- Speech feedback via `spd-say` and desktop notifications.
- Keyboard mode (`--text`) for testing without a microphone.

## Supported voice commands
- "Open Firefox", "Close terminal"
- "Volume up/down", "Set volume to 50", "Mute/unmute"
- "Play/pause", "Next track", "Previous track", "Stop"
- "Brightness up/down", "Set brightness to 70"
- "Take a screenshot", "What's on the clipboard", "Copy <text>"
- "Send a notification", "Lock the screen", "Suspend"

## Setup
```bash
chmod +x setup.sh
sudo ./setup.sh
cp .env.example .env   # add GENO_LLM_API_KEY=your-key (OpenAI-compatible endpoint)
source venv/bin/activate
python main.py             # voice mode
python main.py --text      # keyboard mode
python main.py --no-tts    # disable speech feedback
```

## Environment variables (`.env`)
See `.env.example`. `GENO_LLM_API_KEY` (or `OPENAI_API_KEY`) is required for voice
understanding. `GENO_LLM_BASE_URL` lets you point at a local or compatible endpoint.

## Tests
```bash
python -m unittest discover -s tests -t .
```

## Requirements
Python packages: `sounddevice numpy noisereduce vosk scipy requests langchain langchain-core langchain-openai pydantic` (in `requirements.txt`).
System packages installed by `setup.sh`: `portaudio19-dev python3-venv playerctl
brightnessctl gnome-screenshot wl-clipboard speech-dispatcher libnotify-bin
libglib2.0-bin procps`.

### Optional GUI Automation Dependencies (`dogtail` & `ponytail`)
Native Linux desktop UI automation (`tools.analyze_app_support` and `tools.linux_app_controller`) uses AT-SPI2 via `dogtail` as an optional dependency so that importing non-GUI tools (`web_app_controller`, `web_search`, `window_and_display`, `run_shell_script`, `reminder_tool`, etc.) never initializes AT-SPI2 or Wayland Ponytail at import time:
- **Python optional extra**: `pip install "geno[gui]"` (installs `dogtail>=2.1.2`).
- **System-level AT-SPI2 & Wayland Ponytail packages** (Ubuntu/Debian):
  ```bash
  sudo apt install python3-pyatspi python3-gi gnome-ponytail-daemon python3-gnome-ponytail-daemon
  ```

