# GENO System & Architecture Diagrams

This document describes the production architecture of **GENO** (Bilingual Arabic & English Linux Desktop Voice Assistant by **SIGMA Team CS**) across five Mermaid diagrams:

1. **Multi-Process & Thread Topology** (GUI, Background Daemon, System Tray, Root Voice Login Service, and IPC Lifecycle)
2. **Voice Command & Two-Stage Live History Sequence**
3. **LangGraph Agent Team vs Solo Routing & Tool Ecosystem**
4. **Pre-Login Lock-Screen Voice Unlock & Device-Bound Security Flow**
5. **Data Persistence, Secrets & Universal Packaging Layer**
6. **External MCP Client Architecture (stdio, Streamable HTTP, OAuth 2.0 PKCE & Permission Guard)**

---

## 1. Multi-Process & Thread Architecture

GENO splits its runtime across independent OS processes so closing the desktop window never interrupts hands-free background listening, while stopping or killing the Background Daemon automatically terminates both the GUI and System Tray processes.

```mermaid
flowchart TD
    subgraph GUIProc["Process 1: GUI Process (main.py / src/app.py)"]
        Home["Home Page (Orb, Header, Install Tools, Toasts)"]
        Pages["Lazy Pages (History, Terminal, Settings, Auth, Upgrade, Help)"]
        RTL["Arabic RTL & CustomTkinter Patches (src/gui/rtl.py)"]
        IPCSub["Background IPC Subscriber (src/ipc.py)"]
        Home --- Pages
        Home --- RTL
        IPCSub -->|"Queue -> Tk Main Thread"| Home
    end

    subgraph DaemonProc["Process 2: Background Services Daemon (src/daemon.py)"]
        IPCServer["Thread 3: Unix Socket IPC Server (daemon.sock)"]
        AudioThread["Thread 1: Audio Listener (Wake-Word + VAD + PortAudio Loader)"]
        WorkerThread["Thread 2: AI Agent Worker (STT -> Agent -> TTS -> SQLite)"]
        RemWatcher["Reminder Watcher Thread (Deferred while busy)"]
        CmdQueue[("Command Queue")]

        AudioThread -->|"Recorded WAV"| CmdQueue
        IPCServer -->|"Text / Control / Revive"| CmdQueue
        CmdQueue --> WorkerThread
        RemWatcher -->|"Due / Missed Reminders"| CmdQueue
        WorkerThread -->|"Live Status, Logs, 2-Stage History Refresh"| IPCServer
    end

    subgraph TrayProc["Process 3: Top-Bar System Tray (src/gui/tray.py)"]
        TrayUI["System Python + PyGObject (AyatanaAppIndicator3 / AppIndicator3)"]
        TrayWatch["IPC Watcher + PR_SET_PDEATHSIG"]
        TrayUI --- TrayWatch
    end

    subgraph RootLoginSvc["Process 4: Root Login Keyboard Service (systemd)"]
        LoginHelper["geno-login-helper.service (SO_PEERCRED UID Guard)"]
        YdotoolD["Managed ydotoold (/run/geno-ydotool.sock, 0600)"]
        LoginHelper -->|"Locked / GDM Screen Only"| YdotoolD
    end

    IPCSub <-->|"JSON-Lines over AF_UNIX"| IPCServer
    TrayWatch <-->|"JSON-Lines over AF_UNIX"| IPCServer
    DaemonProc -->|"Spawns & Monitors Child"| TrayProc
    DaemonProc -.->|"daemon_exited / close_gui"| GUIProc
    WorkerThread -->|"AF_UNIX (/run/geno-login-helper.sock)"| LoginHelper
```

---

## 2. Voice Command Execution & Two-Stage Live History Sequence

Every voice turn updates the History page **twice**: first immediately upon transcription with an amber `THINKING` card, and a second time in-place once the agent completes with `DONE` or `FAILED`.

```mermaid
sequenceDiagram
    autonumber
    actor User as User
    participant Audio as Audio Listener Thread
    participant Daemon as Agent Worker Thread
    participant STT as 3-Tier STT (Membership / Cloud / Faster-Whisper)
    participant DB as SQLite DB (history + memory)
    participant Agent as Solo Agent / LangGraph Team
    participant Tools as Linux & Web Tools
    participant TTS as Tiny-Voca (Local PyTorch) / Edge TTS Fallback & Player
    participant GUI as GUI Process (Home & History)

    Note over User,Audio: Phase 1: Hands-Free Capture
    User->>Audio: Speaks wake word "Geno" + command
    Audio->>Audio: PortAudio + noisereduce + speech recording
    Audio->>Daemon: Enqueue recorded WAV path

    Note over Daemon,GUI: Phase 2: Speech-to-Text & Stage-1 History Refresh
    Daemon->>STT: sound_to_text(wav_path, stt_mode, stt_language)
    STT-->>Daemon: Clean transcript (Arabic / English)
    Daemon->>DB: insert_pending_turn(transcript, status="THINKING")
    Daemon->>GUI: IPC transcript + refresh(scope=["history"])
    GUI->>GUI: Render live amber THINKING card immediately

    Note over Daemon,Tools: Phase 3: Reasoning & Multi-Step Tool Execution
    Daemon->>GUI: IPC status="reasoning"
    Daemon->>Agent: invoke(transcript + DB memory context)
    loop Multi-step ReAct / Sub-agent calls
        Agent->>Tools: Execute tool (file_manager, firefox, ocr, shell, etc.)
        Tools-->>Agent: Observation result
    end
    Agent-->>Daemon: Spoken final reply + tools_used

    Note over Daemon,GUI: Phase 4: Stage-2 History Update & Voice Feedback
    Daemon->>DB: finalize_turn(row_id, reply, tools_used, status="DONE")
    Daemon->>GUI: IPC response + refresh(scope=["history"])
    GUI->>GUI: Update same card in-place to DONE / FAILED
    Daemon->>TTS: say(clean_reply, voice_style, speaking_speed)
    TTS-->>Daemon: Audio file
    Daemon->>GUI: IPC status="speaking"
    Daemon->>TTS: Player.play_file(volume)
    Daemon->>GUI: IPC status="waiting"
```

---

## 3. LangGraph Agent Team vs Solo Routing & Resilience

In **Team Mode** (`src/agent/team_graph.py`), requests are classified by the auto-router into direct chat or supervised specialist delegation. Both modes share the same TPM/TPD resilience layer (`src/agent/langchain_agent.py`).

```mermaid
flowchart TD
    Input(["User Transcript + Language"]) --> Router{"Auto-Router (classify_turn)"}

    Router -->|"Casual Chat / General Q&A"| ChatNode["chat_node (Fast Direct Reply)"]
    ChatNode --> LeakCheck{"Leaked JSON Tool Blob?"}
    LeakCheck -->|"Yes: Auto-Escalate"| Supervisor
    LeakCheck -->|"No"| CleanReply["Clean Spoken Reply"]

    Router -->|"Action / Desktop / Web / Files / Vision"| ModeCheck{"Agent Mode?"}
    ModeCheck -->|"Solo Mode"| SoloAgent["GenoLangChainAgent (Single ReAct Loop)"]
    ModeCheck -->|"Team Mode"| Supervisor["parent_supervisor_node (LangGraph Supervisor)"]

    Supervisor -->|"Scoped Tool Delegation"| Specialists
    subgraph Specialists["Scoped Specialist Sub-Agents"]
        S1["browser_agent (Firefox / Playwright / Web Search)"]
        S2["desktop_app_agent (AT-SPI2 / Apps / Window Control)"]
        S3["files_system_agent (file_manager / Shell / Device Status)"]
        S4["vision_ocr_agent (Wayland/X11 OCR + OpenCV UI Roles + Docs)"]
        S5["organizer_agent (Reminders / Tasks / Memory)"]
        S6["media_display_agent (Volume / Brightness / Media / Clipboard)"]
    end

    Specialists --> Supervisor
    Supervisor --> CleanReply
    SoloAgent --> CleanReply

    subgraph Resilience["LLM Provider & Rate-Limit Resilience"]
        ProviderSel["resolve_llm_config (Membership / Cloud / Ollama)"]
        Pacing["Per-Model Pacing + Context Compaction"]
        RetryMW["Outer TPM Retry Middleware (Honors Retry-After)"]
        TPDCool["Per-Model Daily TPD Cooldown -> Automatic Fallback Model"]
        ProviderSel --> Pacing --> RetryMW --> TPDCool
    end

    ChatNode -.-> Resilience
    SoloAgent -.-> Resilience
    Supervisor -.-> Resilience
```

---

## 4. Pre-Login Lock-Screen Voice Unlock & Security Architecture

When the Linux desktop is locked (GDM or locked GNOME session), the OS Keyring is unavailable. GENO automatically switches to a strict lock-screen pipeline where **only** the `system_login` action is permitted and password text is never logged.

```mermaid
flowchart TD
    LockCheck{"Is Screen Locked or on GDM? (loginctl)"}
    LockCheck -->|"Unlocked Desktop"| NormalFlow["Normal GENO Agent Pipeline"]
    LockCheck -->|"Locked / GDM"| STTPriority

    subgraph STTPriority["1. Locked-Screen STT Priority"]
        STT1{"Local Faster-Whisper Installed?"}
        STT1 -->|"Yes"| LocalSTT["Local Faster-Whisper (100% Offline)"]
        STT1 -->|"No"| PreSTT["Pre-Login Membership STT (Device-Bound Scoped JWT)"]
    end

    LocalSTT --> LLMPriority
    PreSTT --> LLMPriority

    subgraph LLMPriority["2. Password Extraction Priority (1 Tool Only: system_login)"]
        LLM1{"Local Ollama Running?"}
        LLM1 -->|"Yes"| LocalLLM["Local Ollama Password Extractor"]
        LLM1 -->|"No"| PreLLM["Pre-Login Membership LLM (GAS + Hardware Hash Check)"]
        PreLLM -->|"Offline / Failed"| RegexFallback["Local Arabic/English Regex Fallback"]
    end

    LocalLLM --> HelperClient
    PreLLM -->|"Extracted"| HelperClient
    RegexFallback --> HelperClient

    subgraph RootGuard["3. Privileged Root Keyboard Service"]
        HelperClient["send_system_login_password()"] -->|"AF_UNIX /run/geno-login-helper.sock (0660)"| PeerCred{"SO_PEERCRED UID == Allowed User?"}
        PeerCred -->|"No"| Reject1["Reject: unauthorized_uid"]
        PeerCred -->|"Yes"| RateLimit{"<= 5 Attempts / Min & Screen Still Locked?"}
        RateLimit -->|"No"| Reject2["Reject: rate_limited / session_not_locked"]
        RateLimit -->|"Yes"| YdoType["Managed ydotoold (/run/geno-ydotool.sock) -> Type + Enter"]
    end
```

---

## 5. Data Persistence, Security & Universal Packaging

```mermaid
flowchart LR
    subgraph Storage["Local User Data & Security"]
        SQLite[("SQLite DB (~/.local/share/geno/geno.db)\nHistory, Preferences, Tasks, Vector Memory, Pre-Login JWT")]
        Keyring[("OS Keyring (secretstorage)\nLLM Keys, STT Keys, Main Auth JWT")]
        HFCache[("Local Model Store / HF Cache\nFaster-Whisper turbo (int8) + Tiny-Voca & CATT")]
        OllamaStore[("Ollama Store\nLocal Bilingual LLMs")]
    end

    subgraph Packaging["Self-Contained Distribution"]
        DebPkg[".deb Package (/opt/geno)\nPortable Python 3.14 + Xft Tk 8.6\nBundled PortAudio + Metainfo + systemd units"]
        AppImgPkg["Type-2 AppImage (SquashFS zstd)\nPortable Python 3.14 + Xft Tk 8.6\nBundled PortAudio + AppRun"]
        SysDeps["system_deps.py (Header Install Tools)\n1-Click pkexec Installer: PortAudio, Tray,\nTesseract, Clipboard, Media, ydotool + Login Service"]
    end

    subgraph CloudBackend["GENO Membership Backend"]
        GAS["Google Apps Script API\nAuth, Plans, FAWATERAK, Pre-Login Token Issuance"]
        Supabase[("Supabase PostgreSQL\nUsers, Subscriptions, Device Pre-Login Tokens")]
        GAS <--> Supabase
    end

    DebPkg --> SQLite
    AppImgPkg --> SQLite
    DebPkg --> Keyring
    AppImgPkg --> Keyring
    SysDeps --> DebPkg
    SysDeps --> AppImgPkg
    SQLite <-->|"Device Fingerprint Hash"| GAS
```

---

## 6. External MCP Client Architecture

GENO integrates an official-SDK **MCP Client** (`src/mcp_client/` + backwards-compatible facade `src/mcp_registry.py`) enabling the AI Agent to connect to and manage multiple external MCP apps (e.g., Gmail, Figma, GitHub, Slack, Notion, Google Calendar, and custom local or remote servers) over **stdio** and **Streamable HTTP** transports.

```mermaid
flowchart TD
    GUI["Settings GUI (src/gui/settings_page.py)\nHTTP & stdio Forms, OAuth Sign-In, Permissions, Live Status"] <-->|"IPC: reload_settings / mcp_*"| Daemon["Background Daemon (src/daemon.py)"]
    GUI --> Registry["Facade (src/mcp_registry.py)"]
    Registry --> Store["Config Store (src/mcp_client/config_store.py)"]
    Store --> SQLite[("SQLite preferences.mcp_client_servers\nNon-secret metadata only")]
    Creds["Credential Store & OAuth Storage\n(src/mcp_client/credentials.py, oauth.py)"] --> Keyring[("OS Keyring (secrets_store.py)\nAPI Keys, OAuth Tokens, Secret Headers & Env")]

    Daemon --> Manager["MCPClientManager (src/mcp_client/manager.py)\nDedicated Asyncio Event Loop Thread"]
    Manager --> Store
    Manager --> Creds

    subgraph Actors["Per-Server Supervised Async Actors (src/mcp_client/session.py)"]
        S1["stdio_client + ClientSession\n(Local CLI servers, shell=False)"]
        S2["streamable_http_client + ClientSession\n(Remote HTTP, Bearer Auth / OAuth 2.0 PKCE)"]
    end
    Manager --> Actors

    Manager --> Adapter["LangChain Tool Adapter (src/mcp_client/tool_adapter.py)\nJSON Schema -> Pydantic v2, mcp__<server>__<tool>"]
    Adapter --> Tools["GENO Tool Registry (src/agent/tools.py)"]
    Tools --> Solo["GenoLangChainAgent (Solo ReAct)"]
    Tools --> Team["GenoAgentTeam (MCP Auto-Router + Dynamic Parent Catalog)"]

    Perm["Permission Engine (src/mcp_client/permissions.py)\nallow / ask_write / ask / deny + ToolAnnotations + Lock-Screen Guard"]
    Solo --> Guard["Tool Confirmation Middleware (wrap_tool_call + interrupt)"]
    Team --> Guard
    Guard --> Perm
    Guard --> Ctrl["GenoController (AR/EN Voice/Text Confirmation)"]
```

Key properties:
- **Safe Async/Sync Bridge**: `MCPClientManager` runs a single daemon `asyncio` event loop thread (`geno-mcp-loop`) with one supervised `asyncio.Task` actor per server so `anyio` cancel scopes always unwind in the owning task and `stdio` child processes terminate cleanly on disconnect/shutdown.
- **Zero Plaintext Secrets**: Non-secret server metadata is stored in SQLite under the reserved system preference key `mcp_client_servers`; all API keys, OAuth 2.0 tokens, secret headers, and secret `stdio` environment variables are isolated in OS Keyring and redacted from logs and tool outputs.
- **Permission & Lock-Screen Controls**: Newly added servers default to `ask_write` (read-only tools execute seamlessly; write/destructive actions pause for bilingual voice/text confirmation via LangGraph `interrupt()`). All external MCP syncs, IPC commands, and tool executions are hard-blocked while the screen is locked.
