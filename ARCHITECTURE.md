# GENO System & Architecture Diagrams

This document provides a complete architectural overview of **GENO** (Bilingual Linux Desktop Voice Assistant) through five detailed diagrams covering the system layers, execution sequence, class structure, controller state machine, and NLU parsing pipeline.

---

## 1. High-Level System Architecture

This diagram illustrates the five core layers of GENO and how data flows from the microphone to desktop action execution and voice feedback.

```mermaid
flowchart TD
    subgraph AudioLayer["1. Audio & Wake-Word Layer"]
        Mic["Microphone"] --> Listener["Listener (sounddevice + noisereduce)"]
        Listener --> Engine["Engine (Vosk Offline Wake-Word)"]
        Engine -->|"Wake-word 'Geno' detected"| WavFile["Temporary Audio File (command.wav)"]
        Player["Player (sounddevice / soundfile)"] --> Speaker["Speakers"]
    end

    subgraph CloudAudioAI["2. Audio AI Layer (STT & TTS)"]
        WavFile -->|"sound_to_text()"| GroqSTT["Groq API (Whisper-large-v3)"]
        GroqSTT -->|"Transcribed Text"| MainLoop["main.py (run_voice_mode / run_text_mode)"]
        EdgeTTS["Microsoft Edge-TTS (say)"] -->|"audio.mp3"| Player
    end

    subgraph CoreController["3. Controller & Safety Layer"]
        MainLoop -->|"handle_text()"| Controller["GenoController"]
        Controller <-->|"Verify confirmation (YES/NO)"| Confirm["ConfirmationHandler"]
        Controller -->|"on_result() -> speak()"| EdgeTTS
    end

    subgraph NLULayer["4. NLU & LangChain Agent Layer"]
        Controller -->|"parse(text)"| Parser["LLMIntentParser"]
        Parser -->|"invoke_raw()"| Agent["GenoLangChainAgent"]
        Agent -->|"ChatOpenAI + Bound Tools"| OpenRouter["OpenRouter / OpenAI LLM"]
        Parser -.->|"Offline or LLM Failure"| Fallback["Regex Keyword Fallback (_fallback_parse)"]
    end

    subgraph ExecutionLayer["5. Action & Tools Layer"]
        Controller -->|"_run_action(intent)"| Registry["ActionRegistry"]
        Registry -->|"app.open / app.close"| Tools["Desktop Tools (open_app / close_app)"]
    end
```

---

## 2. Voice Command Execution Sequence Diagram

This diagram traces the full lifecycle of a voice command step-by-step: from wake-word detection (`"Geno"`), audio capture, Speech-to-Text via Groq, intent extraction via LangChain, safety confirmation for destructive commands, to final execution and Text-to-Speech response via Edge-TTS.

```mermaid
sequenceDiagram
    autonumber
    actor User as User
    participant Listener as audio.Listener
    participant Engine as audio.Engine (Vosk)
    participant Main as main.py
    participant AudioAI as audio_convert (Groq / Edge-TTS)
    participant Controller as GenoController
    participant Parser as LLMIntentParser
    participant Agent as GenoLangChainAgent
    participant Registry as ActionRegistry
    participant Player as audio.Player

    Note over User,Engine: Phase 1: Wake-Word Detection
    User->>Listener: Speaks into microphone
    Listener->>Engine: get_chunk() + reduce_noise()
    Engine->>Engine: Vosk detects wake-word "Geno"
    Engine->>Player: play_file("public/listening.mp3")
    Engine->>Listener: start_recording()

    Note over User,Engine: Phase 2: Command Recording
    User->>Listener: Speaks command (e.g., "Close Firefox")
    Listener->>Engine: Accumulates audio chunks (add_recorded_chunk)
    Engine->>Listener: stop_recording("command.wav")
    Engine->>Player: play_file("public/stop_listening.mp3")
    Engine->>Main: caller("command.wav") -> run_voice_mode()

    Note over Main,AudioAI: Phase 3: Speech-to-Text (STT)
    Main->>AudioAI: sound_to_text("command.wav")
    AudioAI-->>Main: Transcript: "Close Firefox"
    Main->>AudioAI: delete_audio("command.wav")

    Note over Main,Agent: Phase 4: Intent Parsing via LangChain
    Main->>Controller: handle_text("Close Firefox")
    Controller->>Controller: detect_language() -> "en"
    Controller->>Parser: parse("Close Firefox")
    Parser->>Agent: invoke_raw("Close Firefox")
    Agent-->>Parser: AIMessage (tool_calls: close_app(app_name="firefox"))
    Parser-->>Controller: Intent(name="app.close", entities={"app_name": "firefox"}, requires_confirmation=True)

    Note over Controller,Player: Phase 5: Safety Verification & User Confirmation
    alt Destructive Command (requires_confirmation == True)
        Controller->>Controller: state = State.CONFIRMING
        Controller->>Main: on_result(awaiting_confirmation=True, message="Are you sure you want to proceed?")
        Main->>AudioAI: say("Are you sure you want to proceed?", "en")
        AudioAI-->>Main: "audio.mp3"
        Main->>Player: play_file("audio.mp3")
        User->>Controller: Replies: "Yes"
        Controller->>Controller: confirm.interpret("Yes") -> ConfirmationResult.YES
    end

    Note over Controller,Player: Phase 6: Action Execution & TTS Response
    Controller->>Registry: get("app.close")
    Registry-->>Controller: close_app handler
    Controller->>Registry: close_app(app_name="firefox")
    Registry-->>Controller: ActionResult
    Controller->>Controller: _reset() -> state = State.IDLE
    Controller->>Main: on_result(intent, result)
    Main->>AudioAI: say(response, "en")
    AudioAI-->>Main: "audio.mp3"
    Main->>Player: play_file("audio.mp3")
    Main->>AudioAI: delete_audio("audio.mp3")
```

---

## 3. NLU Intent Parsing & Fallback Flowchart

This diagram shows how `LLMIntentParser` processes user transcripts with fault tolerance—supporting LangChain tool calls, structured JSON validation, and offline regex fallback.

```mermaid
flowchart TD
    Start(["Receive Transcript: parser.parse(text)"]) --> HasKey{"Is LLM API Key configured?"}

    HasKey -->|"No"| Fallback["_fallback_parse(text)\nBilingual Arabic/English Regex Matcher"]
    HasKey -->|"Yes"| CallAgent["Invoke GenoLangChainAgent.invoke_raw(text)"]

    CallAgent --> CallSuccess{"Did LLM request succeed?"}
    CallSuccess -->|"No (Network Error / Timeout)"| Fallback

    CallSuccess -->|"Yes"| CheckToolCall{"Did LLM return a Tool Call?\n(open_app / close_app)"}
    CheckToolCall -->|"Yes"| ToolToIntent["Convert Tool Call to Intent\n(confidence = 0.95)"]

    CheckToolCall -->|"No (Plain JSON Text)"| ValidateJSON["_validate(content)\nValidate JSON via IntentSchema"]
    ValidateJSON --> IsUnknown{"Is parsed intent 'unknown'?"}

    IsUnknown -->|"Yes"| TryFallback["Try _fallback_parse(text) as secondary check"]
    IsUnknown -->|"No"| ReturnIntent(["Return Final Intent Object"])

    ToolToIntent --> ReturnIntent
    Fallback --> ReturnIntent
    TryFallback --> ReturnIntent
```

---

## 4. Class Diagram

This diagram shows all classes, dataclasses, and enumerations in the project, including their attributes, methods, and relationships.

```mermaid
classDiagram
    direction TB

    class Config {
        +LLMConfig llm
        +AgentConfig agent
    }

    class LLMConfig {
        +str base_url
        +str model
        +str api_key
        +float temperature
        +float timeout
        +int max_tokens
    }

    class AgentConfig {
        +float command_timeout
        +float confirm_timeout
        +bool confirm_destructive
        +bool tts
        +str log_level
    }

    class State {
        <<enumeration>>
        IDLE
        CONFIRMING
    }

    class ConfirmationResult {
        <<enumeration>>
        YES
        NO
        UNKNOWN
    }

    class ConfirmationHandler {
        +Set~str~ YES_WORDS
        +Set~str~ NO_WORDS
        +interpret(text: str) ConfirmationResult
        +detect_language(text: str) str
    }

    class GenoController {
        +Config config
        +LLMIntentParser parser
        +ActionRegistry registry
        +Callable on_result
        +ConfirmationHandler confirm
        +State state
        +str command_text
        +Optional~Intent~ current_intent
        +str current_language
        +handle_text(text: str) void
        -_execute_command() void
        -_handle_confirm(text: str) void
        -_run_action(intent: Intent) void
        -_message(arabic: str, english: str) str
        -_reset() void
    }

    class Intent {
        +str name
        +Dict~str, Any~ entities
        +float confidence
        +str raw_text
        +bool requires_confirmation
        +unknown(raw_text: str)$ Intent
    }

    class IntentSchema {
        +str name
        +Dict~str, Any~ entities
        +float confidence
    }

    class LLMIntentParser {
        +LLMConfig config
        +Optional~Session~ session
        -Optional~Runnable~ _llm
        -Optional~GenoLangChainAgent~ _agent
        -bool _bind_tools
        +ChatPromptTemplate prompt
        +chain() Runnable
        +parse(text: str) Intent
        -_parse_via_session(text: str) Intent
        +_validate(content: str, raw_text: str)$ Intent
    }

    class GenoLangChainAgent {
        +LLMConfig config
        +List~BaseTool~ tools
        -Dict~str, BaseTool~ _tool_map
        +ChatPromptTemplate prompt
        +chain() Runnable
        +invoke_raw(text: str) Any
        +invoke_for_intent(text: str) Optional~Intent~
        +execute_tool(tool_name: str, args: Dict) Optional~str~
        +_message_to_intent(message: Any, raw_text: str)$ Optional~Intent~
    }

    class ActionRegistry {
        -Dict~str, Handler~ _handlers
        +register(intent_name: str, handler: Handler) void
        +get(intent_name: str) Optional~Handler~
        +__contains__(intent_name: str) bool
    }

    class ActionResult {
        +bool success
        +str message
        +Dict~str, Any~ data
    }

    class Engine {
        -Model __model
        -KaldiRecognizer __rec
        -Listener __listener
        -Player __player
        +Callable caller
        -List~str~ __keyword_variations
        +start_streaming() void
    }

    class Listener {
        -int __channels
        -int __rate
        -int __block_size
        -Queue __q
        -List __recorded_frames
        -bool __is_recording
        -ndarray __noise_profile
        +is_recording() bool
        +audio_callback(indata, frames, time, status) void
        +get_chunk() ndarray
        +listen(seconds: int) ndarray
        +reduce_noise(audio_chunk, prop_decrease: float) bytes
        +stream(dtype: str) InputStream
        +start_recording() void
        +add_recorded_chunk(chunk: bytes) void
        +stop_recording(save_path: str) Tuple
    }

    class Player {
        -int __rate
        -int __channels
        +play(audio_data, blocking: bool) void
        +play_file(file_path: str) void
        +stop() void
    }

    Config *-- LLMConfig
    Config *-- AgentConfig
    GenoController --> Config : uses
    GenoController --> State : tracks
    GenoController *-- ConfirmationHandler
    GenoController --> LLMIntentParser : parses text
    GenoController --> ActionRegistry : dispatches actions
    GenoController --> Intent : manages
    ConfirmationHandler --> ConfirmationResult : returns
    LLMIntentParser --> GenoLangChainAgent : delegates tool calling
    LLMIntentParser --> LLMConfig : configured by
    LLMIntentParser ..> IntentSchema : validates with
    LLMIntentParser ..> Intent : produces
    GenoLangChainAgent --> LLMConfig : configured by
    GenoLangChainAgent ..> Intent : converts tool call
    ActionRegistry ..> ActionResult : handlers return
    Engine *-- Listener : captures audio
    Engine *-- Player : plays feedback
```
