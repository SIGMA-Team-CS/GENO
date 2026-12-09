# GENO

**Hands-Free Bilingual (Arabic & English) AI Desktop Voice Assistant for Linux**

Built by [SIGMA Team CS](https://github.com/SIGMA-Team-CS) · [Project Repository](https://github.com/SIGMA-Team-CS/GENO) · [Architecture Diagrams](ARCHITECTURE.md)

GENO lets you control your Linux desktop completely hands-free using natural Arabic or English voice commands — from opening apps, browsing the web, managing files, reading screens/documents, and controlling system settings, all the way to setting reminders and unlocking a locked screen by voice.

---

## Highlights & Features

- **Hands-Free Wake-Word & Voice Capture**
  - Always-on wake-word detection (`"Geno"`) via local offline wake-word models + spectral noise reduction (`noisereduce`), or direct speech mode without wake word.
  - Bundled PortAudio loader (`src/audio/portaudio_loader.py`) so microphone capture works out of the box even on minimal/offline installs.
- **Local Arabic-English Code-Switching TTS (Tiny-Voca Default + Edge TTS Fallback)**
  - Runs [`oddadmix/tiny-voca-arabic-code-switching`](https://huggingface.co/oddadmix/tiny-voca-arabic-code-switching) locally via PyTorch for natural Arabic + English mixed speech (`"اجتماع الـ team على Zoom"`), loaded once lazily on first utterance and reused across turns.
  - Keeps Microsoft **Edge TTS** available as an optional provider or automatic fallback when local inference is unavailable.
- **3-Tier AI & Voice Processing Modes**
  - **👑 GENO Membership (Default):** Managed AI & Voice transcription out of the box (Free & Echo plans).
  - **☁ Cloud Providers:** Bring your own OpenAI-compatible / Groq / OpenRouter / Gemini API keys stored securely in the OS Keyring (`secretstorage` / `keyring`).
  - **🔒 Local / On-Device:** 100% offline Speech-to-Text via **Faster-Whisper `turbo`** (`int8` CPU) and local tool-calling LLMs via **Ollama** (`qwen2.5`, `llama3.2`, `gemma3`, `qwen3`) with 1-click download & hardware-aware model selection.
- **Dual Agent Modes (Solo & LangGraph Agent Team)**
  - **Solo Mode:** Fast single ReAct agent with full bilingual tool access.
  - **Team Mode:** LangGraph supervisor routing requests across specialized scoped sub-agents (`browser`, `desktop_app`, `files_system`, `vision_ocr`, `organizer`, `media_display`) with automatic TPM retry & per-model TPD cooldown fallback.
- **Rich Linux Desktop Automation**
  - **Apps & UI Control:** Launch/focus/close desktop apps, AT-SPI2 inspection, and Wayland/X11 OCR + OpenCV UI-role detection (`BUTTON` / `INPUT` / `ROW`) with RemoteDesktop clicking & typing.
  - **Web & Browser Automation:** Playwright/Firefox browser control + web search.
  - **Smart Local File Manager:** Fuzzy search, browse, read, create, append, copy, move, and protected delete with Arabic/English folder aliases.
  - **Vision & Document Reader:** Screen OCR (Arabic & English via Tesseract) plus `.docx` / `.odt` / PDF document reading.
  - **System, Media, & Organizer:** Volume, brightness, screenshots, clipboard, Wi-Fi/system status, shell execution with destructive-action confirmation, natural-language reminders & persistent SQLite + vector memory.
- **Voice Lock-Screen Login (Secure Pre-Login Service)**
  - Automatically falls back on locked screens to Local Whisper / scoped device-bound Pre-Login Membership STT -> Local Ollama / Pre-Login Membership LLM -> deterministic regex fallback, sending keystrokes strictly through a root `SO_PEERCRED`-verified Unix socket service (`geno-login-helper.service` + managed `ydotoold`).
- **Modern Dark Desktop GUI + Top-Bar Tray**
  - Independent **GUI Process** (CustomTkinter with full Arabic RTL support, live animated voice orb, 2-stage `THINKING -> DONE/FAILED` History, Terminal logs, Settings, and 1-click **`⬇ Install Tools`** header installer), **Background Daemon Process** (`geno-daemon`), and **Top-Bar Tray Indicator** (`tray.py`).

---

## Installation

### Option 1: Universal `.deb` Package (Ubuntu 22.04+, Debian, Linux Mint)
Bundles portable Python 3.14, Xft-enabled Tcl/Tk 8.6, PortAudio, and all Python dependencies under `/opt/geno` for fast offline installation:

```bash
sudo apt install ./dist/geno_0.1.0_amd64.deb
```

Launch from **Show Apps -> GENO**, or from terminal:
```bash
geno
```

> **Tip:** Optional Linux helper tools (`tesseract-ocr`, `wl-clipboard`/`xclip`, `playerctl`, `brightnessctl`, `libnotify-bin`, `gnome-screenshot`, `gir1.2-ayatanaappindicator3-0.1`, `libportaudio2`, and `ydotool` + `geno-login-helper.service`) can be installed anytime in one click via the **`⬇ Install Tools`** button in GENO's header or Settings.

### Option 2: Portable `AppImage` (Ubuntu, Fedora, Arch, Mint, openSUSE)
```bash
chmod +x dist/GENO-0.1.0-x86_64.AppImage
./dist/GENO-0.1.0-x86_64.AppImage
```

### Option 3: Run from Source (Development)
```bash
git clone https://github.com/SIGMA-Team-CS/GENO.git
cd GENO
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
```

---

## CLI Usage

```bash
geno                    # Launch GUI (auto-starts detached background daemon)
geno --daemon           # Run ONLY the Background Services Daemon
geno --status           # Show daemon status, uptime, and PID
geno --stop-daemon      # Stop daemon (also cleanly closes GUI & Tray)
geno --text             # Interactive terminal text mode
geno --text --speak     # Interactive terminal text mode with TTS speech
geno --logs             # Follow live background daemon logs
```

---

## Text-to-Speech (Tiny-Voca Local Default & Edge TTS Fallback)

GENO defaults to local PyTorch inference using [`oddadmix/tiny-voca-arabic-code-switching`](https://huggingface.co/oddadmix/tiny-voca-arabic-code-switching) (4.54M parameters, 24 kHz mono, Arabic-English code-switching with `arcs_female` and `arcs_male` voices). Microsoft Edge TTS remains available as a configurable provider or automatic fallback.

### 1. Install Local TTS Dependencies

On **CPU-only Linux** machines, install the lightweight CPU PyTorch wheel and `onnxruntime` before `catt-tashkeel==1.0.2` (to avoid downloading heavyweight CUDA libraries):

```bash
source venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install onnxruntime huggingface_hub soundfile
python -m pip install --no-deps catt-tashkeel==1.0.2
```

On machines with an NVIDIA GPU, you can install standard `torch` and `catt-tashkeel==1.0.2` directly (or `pip install -e ".[tts-local]"`).

### 2. Pre-Download Model Weights (Optional, Recommended for Offline Use)

GENO **never** downloads model weights during application startup. Weights are loaded lazily on first speech synthesis, or you can pre-download both Tiny-Voca (~24 MB) and the CATT Arabic diacritizer (~86 MB) once:

```bash
PYTHONPATH=src ./venv/bin/python -m audio.tts.tiny_voca --download --include-diacritizer
```

Test standalone synthesis from the CLI:

```bash
PYTHONPATH=src ./venv/bin/python -m audio.tts.tiny_voca \
  --text "اجتماع الـ team سيكون غدا على Zoom، فلا تنس مراجعة الـ slides." \
  --voice arcs_female \
  --output /tmp/geno_test.wav
```

### 3. Configuration & Provider Switching

Configure TTS via **Settings -> Voice** (`Speech engine`: `Tiny-Voca` / `Edge TTS`, voice: `Female` / `Male`), SQLite preferences (`tts_provider`, `tts_voice`, `tts_fallback_to_edge`), or `.env` / environment variables:

```bash
GENO_TTS_PROVIDER=tiny_voca          # tiny_voca (default) | edge
GENO_TTS_FALLBACK=true               # Fallback to Edge TTS if Tiny-Voca fails
GENO_TINY_VOCA_VOICE=arcs_female     # arcs_female | arcs_male
GENO_TINY_VOCA_MODEL_DIR=            # Optional local path to Tiny-Voca snapshot
GENO_TINY_VOCA_DEVICE=cpu            # cpu | cuda
GENO_TINY_VOCA_LOCAL_ONLY=false      # true = strictly offline, never download on demand
```

> **Code-switching tip:** For Arabic definite articles attached to English words, Tiny-Voca recognizes tatweel notation such as `الـ team`, `بالـ email`, and `للـ app`, applying natural sun/moon assimilation.

---

## Building Packages

Both universal packaging scripts live under `packaging/`:

```bash
# 1. Fetch cached portable Python + Xft Tk + AppImage runtime (first time only)
./venv/bin/python packaging/fetch_runtime_assets.py

# 2. Build universal .deb package -> dist/geno_0.1.0_amd64.deb
./packaging/deb/build_deb.sh 0.1.0

# 3. Build portable AppImage -> dist/GENO-0.1.0-x86_64.AppImage
./packaging/appimage/build_appimage.sh 0.1.0
```

---

## Running Tests

```bash
PYTHONPATH=src ./venv/bin/python -m unittest tests/test_geno_core_suite.py -v
PYTHONPATH=src ./venv/bin/python -m unittest tests/test_tts_tiny_voca.py tests/test_tts_integration.py tests/test_tts_e2e_phase4.py -v
```

---

## Project Structure

```text
GENO/
├── main.py                       # Thin entrypoint delegating to src/app.py
├── src/
│   ├── app.py                    # CLI & GUI Process launcher
│   ├── daemon.py                 # Background Services Process (Audio, Agent, IPC, Tray)
│   ├── ipc.py                    # Unix Domain Socket JSON-Lines IPC server & client
│   ├── audio/                    # Listener, Wake-Word Engine, Faster-Whisper/Cloud/Membership STT, Tiny-Voca & Edge TTS, PortAudio loader
│   ├── agent/                    # GenoController, LangChain ReAct Agent, LangGraph Agent Team, Tool Registry
│   ├── tools/                    # Desktop, Firefox/Playwright, OCR/Screen, File Manager, Reminders, Shell, Voice Login Helper
│   ├── database/                 # SQLite manager, History, Preferences, Tasks, Vector Memory
│   ├── gui/                      # CustomTkinter pages (Home, History, Terminal, Settings, Auth, Upgrade, Help, Tray, RTL)
│   ├── assets/                   # Unified icons (src/assets/icons/) and audio chimes (src/assets/sounds/)
│   ├── backend_client.py         # Auth, Membership plans, FAWATERAK checkout, Pre-Login token client
│   ├── device_identity.py        # Hardware-bound fingerprint & secure SQLite pre-login token store
│   ├── local_models.py           # Faster-Whisper turbo & Ollama model provisioning
│   ├── secrets_store.py          # OS Keyring secret storage
│   └── system_deps.py            # Cross-distro Linux dependency checker & 1-click pkexec installer
├── packaging/
│   ├── deb/build_deb.sh          # Universal self-contained .deb builder
│   ├── appimage/build_appimage.sh# Portable Type-2 AppImage builder
│   └── systemd/                  # geno-login-helper.service template
├── data/                         # .desktop entries & AppStream metainfo.xml
├── tests/                        # Core unit test suite
├── ARCHITECTURE.md               # System & sequence architecture diagrams
└── LICENSE                       # GENO Sustainable Use & Paid Features License
```

---

## License

GENO is distributed under the **GENO Sustainable Use & Paid Features License** — see [LICENSE](LICENSE) for details.  
Copyright (c) 2026 **SIGMA Team CS**.
