# Implementation Plan

## Overview
Build an offline-speech, wake-word-activated Linux voice agent ("Geno") that listens continuously, transcribes speech with the existing Vosk model, understands intent via an OpenAI-compatible LLM API (`requests`), asks for confirmation on destructive actions, and executes core desktop operations (apps, volume, media, brightness, screenshots, clipboard, notifications, lock/suspend).

Target environment (investigated): Ubuntu GNOME on **Wayland**, Python 3.14 venv, tools present: `amixer`, `gdbus`, `gsettings`, `notify-send`, `xclip`, `xsel`, `spd-say`. Missing (installed by `setup.sh`, with fallbacks in code): `playerctl`, `brightnessctl`, `gnome-screenshot`, `wl-clipboard`, `pactl`.

Design principles:
- Safety: the LLM only returns an intent name + entities; the name is validated against an allowlist, entities are sanitised, and subprocesses are always invoked with argument lists (never `shell=True`).
- Each OS capability has a primary tool and a GNOME/Wayland fallback.
- Controller is a transcript-driven state machine (IDLE -> LISTENING -> CONFIRMING), so it is unit-testable without audio.
- `--text` mode lets the agent be driven from the keyboard for testing.

## Types
- `Intent(name, entities, confidence, raw_text, requires_confirmation)` — `geno/nlu/intent.py`
- `ActionResult(success, message, data)` — `geno/actions/base.py`
- `AudioConfig`, `LLMConfig`, `AgentConfig`, `Config` — `geno/config.py`
- `DesktopEntry(desktop_id, path, name, exec_name)` — `geno/desktop/gnome.py`
- `State` enum (IDLE, LISTENING, CONFIRMING) — `geno/agent/controller.py`
- `IntentParseError` — `geno/nlu/parser.py`

## Files
New:
- `geno/__init__.py`, `geno/config.py`, `geno/utils/{__init__,logging}.py`
- `geno/audio/{__init__,capture,transcriber}.py`
- `geno/nlu/{__init__,intent,parser}.py`
- `geno/desktop/{__init__,shell,gnome}.py` (subprocess helpers, .desktop lookup, MPRIS, brightness via gdbus)
- `geno/actions/{__init__,base,apps,audio,media,display,system}.py`
- `geno/agent/{__init__,registry,controller}.py`
- `geno/safety/{__init__,confirm}.py`, `geno/tts/{__init__,speaker}.py`
- `tests/{__init__,test_parser,test_actions,test_controller,test_audio}.py`
- `.env.example`

Modified: `main.py` (bootstrap, `--text`, `--no-tts`), `setup.sh` (extra apt packages), `README.md` (usage). `requirements.txt` unchanged (no new Python deps). `linux/audio/read_audio.py` kept as reference.

## Functions
- Audio: `AudioCapture.capture_noise_profile/stream/flush/read_clean_block/denoise`, `float_to_int16_bytes`; `VoskTranscriber.process/reset`.
- NLU: `LLMIntentParser.parse`, `needs_confirmation`.
- Desktop: `shell.run/tool_exists/spawn_detached/feed_stdin`; `gnome.find_desktop_entry/launch_desktop_entry/list_mpris_players/mpris_call/get_brightness/set_brightness`.
- Actions: `open_app, close_app, set_volume, adjust_volume, set_mute, get_volume, media_command, set_brightness, adjust_brightness, take_screenshot, notify, clipboard_write, clipboard_read, lock_screen, suspend`.
- Agent: `ActionRegistry.register/get`, `build_default_registry`, `GenoController.handle_transcript/handle_text/tick/run`.
- Safety/TTS: `ConfirmationManager.prompt_for/interpret`, `Speaker.say`.

## Classes
`AudioCapture`, `VoskTranscriber`, `LLMIntentParser`, `ActionRegistry`, `GenoController`, `ConfirmationManager`, `Speaker`.

## Dependencies
Python: none new (`sounddevice, numpy, noisereduce, vosk, scipy, requests` already listed). System (apt): add `playerctl brightnessctl gnome-screenshot wl-clipboard speech-dispatcher libnotify-bin libglib2.0-bin procps`.
Config via env vars (`GENO_LLM_API_KEY` / `OPENAI_API_KEY`, `GENO_LLM_BASE_URL`, `GENO_LLM_MODEL`, `GENO_WAKE_WORDS`, ...) with an optional `.env` read by a small built-in loader.

## Testing
`python -m unittest discover -s tests -t .` — mocked `requests` session and `shell` helpers; fake parser/speaker/clock for controller state-machine tests; fake Vosk recognizer for transcriber. Plus a manual `python main.py --text` smoke test.

## Implementation Order
1. Config + logging + `.env.example`
2. Desktop helpers (`shell`, `gnome`)
3. Action modules + `ActionResult`
4. NLU (`intent`, `parser`)
5. Registry, confirmation, TTS
6. Audio capture/transcriber
7. Controller
8. `main.py`, `setup.sh`, README
9. Tests, run them
10. Smoke test in `--text` mode
