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

