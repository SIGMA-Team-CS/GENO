# GENO — Implementation Plan

## Overview
Geno is a wake-word-activated Linux voice assistant that captures and cleans microphone audio, transcribes speech offline, understands natural-language commands through an LLM agent with offline fallback, confirms destructive operations, executes desktop actions safely on Linux, provides spoken feedback, and offers a desktop graphical interface.

## Teams

### TEAM AI (Mohamed Abutaleb, Mohamed Abdelrazik)
Responsible for the intelligence and language layer of Geno, including speech-to-text recognition and model evaluation, wake-word handling, natural-language intent understanding, LLM agent tool-calling, offline command fallback, and multilingual command support.

### TEAM LINUX (Ahmed Hisham, Abdelrahim)
Responsible for the Linux operating system and hardware layer, including microphone capture and noise reduction, safe system command execution, GNOME and Wayland desktop integration, application control, audio/media/display/system actions, text-to-speech playback, and system package setup.

### TEAM System Design (Adham Fady)
Responsible for the overall system architecture and cross-team integration, including shared component contracts, core agent state management, destructive-action confirmation logic, configuration management, runtime orchestration across voice, text, and GUI modes, and cross-team integration review.

### TEAM GUI (Mohamed Gaber, Mohamed Ayman)
Responsible for the desktop graphical user interface and user experience, including the main voice-control window, visual state indicators, navigation views, quick-command actions, and smooth non-blocking connection between the interface and the core controller.

## External MCP Client Integration (Completed)
GENO includes a modular **MCP Client** (`src/mcp_client/` + `src/mcp_registry.py`) built on the official MCP Python SDK (`mcp`) across six verified phases:
- **Phase 1 — Core Models, OS Keyring Credentials & Config Store**: Typed `MCPServerConfig` (`streamable_http` & `stdio`), structured OS Keyring secret bundles + redaction (`src/mcp_client/credentials.py`, `src/secrets_store.py`), reserved SQLite preference `mcp_client_servers` (`src/database/user_preference.py`), and `mcpServers` JSON import/export.
- **Phase 2 — Official SDK Transports, OAuth 2.0 PKCE & Connection Manager**: `stdio_client` and `streamable_http_client` transports, Keyring-backed `OAuthClientProvider` + loopback browser callback (`src/mcp_client/oauth.py`), single-task per-server async session actors (`src/mcp_client/session.py`), and multi-server `MCPClientManager` (`src/mcp_client/manager.py`).
- **Phase 3 — Permission Engine & LangChain Tool Adapter**: Granular permission modes (`allow`, `ask_write`, `ask`, `deny`), allow/deny globs, MCP `ToolAnnotations` + conservative heuristics, lock-screen hard block (`src/mcp_client/permissions.py`), and JSON Schema → Pydantic v2 LangChain `StructuredTool` adapter (`src/mcp_client/tool_adapter.py`).
- **Phase 4 — AI Agent Integration**: Dynamic MCP tool registration in `src/agent/tools.py`, LangGraph `interrupt()` confirmation middleware & memory-preserving `refresh_tools()` in `src/agent/langchain_agent.py`, bilingual AR/EN prompts in `src/agent/controller.py`, and MCP-aware auto-routing + dynamic Parent catalog in `src/agent/team_graph.py`.
- **Phase 5 — Daemon Lifecycle, Hot-Reload & IPC**: Non-blocking startup sync, live `reload_settings` hot-reload, `"geno.mcp"` log streaming, lock-screen isolation, clean teardown on shutdown, and `mcp_status` / `mcp_list_tools` / `mcp_test_server` / `mcp_reconnect` IPC commands (`src/daemon.py`, `src/ipc.py`).
- **Phase 6 — Settings GUI Client & End-to-End Verification**: Transport (`HTTP` / `Local (stdio)`), OAuth Sign In, safety policy selector, enable/disable toggle, real SDK Test, and live daemon status badges in `src/gui/settings_page.py`, plus full documentation and automated end-to-end tests (`tests/test_mcp_client_phase1.py` through `tests/test_mcp_client_phase6.py`).

## Local Tiny-Voca TTS Integration (Completed)
Integrated [`oddadmix/tiny-voca-arabic-code-switching`](https://huggingface.co/oddadmix/tiny-voca-arabic-code-switching) as GENO's default local PyTorch TTS provider with Edge TTS retained as an optional fallback (see [`docs/tiny_voca_tts_plan.md`](docs/tiny_voca_tts_plan.md)):
- **Phase 1 — Pipeline Audit & Plan**: Audited `src/audio/audio_convert.py`, `src/audio/player.py`, `src/daemon.py`, `src/app.py`, `src/config.py`, `src/database/user_preference.py`, and `src/gui/settings_page.py`, plus Tiny-Voca model assets, dependencies, and audio formats.
- **Phase 2 — Tiny-Voca Provider & Standalone Inference**: Modular `src/audio/tts/` provider layer (`TinyVocaProvider`, `EdgeTTSProvider`, `TTSManager`, PCM_16 WAV normalization) with lazy singleton loading and standalone verification (`tests/test_tts_tiny_voca.py`).
- **Phase 3 — GENO Interface & Config Integration**: Routed `say()` through `TTSManager`, preserved speech punctuation/tatweel in `sanitize_for_speech()`, and wired provider/voice/fallback configuration across env, SQLite preferences, daemon, CLI, and Settings GUI while keeping `Player.play_file` untouched (`tests/test_tts_integration.py`).
- **Phase 4 — Multilingual QA, Benchmarks & Docs**: Verified Arabic, English, Arabic-English code-switching, CPU performance/RTF, model reuse, `Player.play_file` playback compatibility, and Edge TTS fallback (`tests/test_tts_e2e_phase4.py`); documented installation and usage in `README.md`, `ARCHITECTURE.md`, and `pyproject.toml`.
