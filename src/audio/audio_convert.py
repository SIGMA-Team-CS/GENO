from groq import Groq
from dotenv import load_dotenv
import edge_tts
import array
import math
import os
import re
import wave

from config import load_env_file
from paths import PROJECT_ROOT, get_cache_dir

# ---------------------- load Api KEY from .env file ----------------------
load_env_file()
load_dotenv(PROJECT_ROOT / ".env")

# ---------------------- connect to the model -----------------------------
class STTNotConfiguredError(RuntimeError):
    """Raised when no speech-to-text backend (Offline Whisper, Groq, OpenAI, or Subscription) is available."""


_groq_clients: dict[str, Groq] = {}
_openai_clients: dict[str, object] = {}


def _get_groq_api_key() -> str:
    """Resolve Groq API key from OS Keyring (STT key first, then LLM key) or `.env`."""
    try:
        from secrets_store import get_stt_api_key

        kr_key = (get_stt_api_key("Groq", fallback_to_llm=True) or "").strip()
        if kr_key:
            return kr_key
    except Exception:
        pass
    env_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if env_key:
        return env_key
    # Only reuse GENO_LLM_API_KEY if it looks like a Groq key (`gsk_...`) or base URL is Groq
    llm_key = (os.getenv("GENO_LLM_API_KEY") or "").strip()
    llm_url = (os.getenv("GENO_LLM_BASE_URL") or "").lower()
    if llm_key and (llm_key.startswith("gsk_") or "groq.com" in llm_url):
        return llm_key
    return ""


def _get_openai_api_key() -> str:
    """Resolve OpenAI API key from OS Keyring (STT key first, then LLM key) or env."""
    try:
        from secrets_store import get_stt_api_key

        kr_key = (get_stt_api_key("OpenAI", fallback_to_llm=True) or "").strip()
        if kr_key:
            return kr_key
    except Exception:
        pass
    env_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if env_key:
        return env_key
    llm_key = (os.getenv("GENO_LLM_API_KEY") or "").strip()
    llm_url = (os.getenv("GENO_LLM_BASE_URL") or "").lower()
    if llm_key and "api.openai.com" in llm_url:
        return llm_key
    return ""


def _get_deepgram_api_key() -> str:
    """Resolve Deepgram API key from OS Keyring (`Speech to text -> Deepgram`) or env."""
    try:
        from secrets_store import get_stt_api_key

        kr_key = (get_stt_api_key("Deepgram", fallback_to_llm=False) or "").strip()
        if kr_key:
            return kr_key
    except Exception:
        pass
    return (os.getenv("DEEPGRAM_API_KEY") or "").strip()


def _get_active_stt_config() -> tuple[str, str]:
    """Read configured Cloud STT `(provider_name, model_name)` from SQLite preferences."""
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager
        from llm_providers import get_stt_provider

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        prov = (UserPreferenceManager.get_value("stt_provider", "Groq") or "Groq").strip()
        spec = get_stt_provider(prov)
        model = (UserPreferenceManager.get_value("stt_model", spec.default_model) or spec.default_model).strip()
        return spec.name, model
    except Exception:
        return "Groq", "whisper-large-v3-turbo"


def _get_groq_client(api_key: str) -> Groq:
    client = _groq_clients.get(api_key)
    if client is None:
        client = Groq(api_key=api_key)
        _groq_clients[api_key] = client
    return client


def _get_openai_client(api_key: str):
    client = _openai_clients.get(api_key)
    if client is None:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        _openai_clients[api_key] = client
    return client


def _get_active_ai_mode() -> str:
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        return (UserPreferenceManager.get_value("ai_mode", "provider") or "provider").strip().lower()
    except Exception:
        return "provider"


def has_any_stt_backend(*, process_offline: bool = False) -> bool:
    """Return True if at least one voice-to-text backend is currently ready."""
    try:
        from local_models import is_whisper_turbo_installed

        if is_whisper_turbo_installed():
            return True
    except Exception:
        pass
    if _get_groq_api_key() or _get_openai_api_key() or _get_deepgram_api_key():
        return True
    if _get_active_ai_mode() == "subscription":
        try:
            from backend_client import get_auth_session

            if get_auth_session():
                return True
        except Exception:
            pass
    return False


def _get_client():
    api_key = _get_groq_api_key()
    if not api_key:
        raise STTNotConfiguredError(
            "No voice recognition key configured. Add a Groq API key in Settings -> AI Providers, "
            "or download Offline Whisper in Settings -> System."
        )
    return _get_groq_client(api_key)


DEFAULT_STT_PROMPT = (
    "Geno, open, close, search, Chrome, Firefox, YouTube, Settings, Calculator, volume, brightness, Wi-Fi, Bluetooth, reminder, yes, no. "
    "جينو، افتح، اقفل، ابحث عن، جوجل كروم، فايرفوكس، يوتيوب، الإعدادات، الآلة الحاسبة، الصوت، السطوع، واي فاي، بلوتوث، تذكير، نعم، لا."
)

# Strictly restrict auto-detected STT output to Arabic or English only
_ALLOWED_STT_LANGS = frozenset({"ar", "arabic", "en", "english"})
# Languages Whisper frequently confuses specifically with Arabic dialects on noisy mics
_ARABIC_CONFUSED_LANGS = frozenset(
    {"ur", "urdu", "fa", "persian", "ps", "pashto", "sd", "sindhi", "ckb", "ku", "he", "hebrew", "iw"}
)


def _is_ar_or_en_letter(ch: str) -> bool:
    code = ord(ch)
    if (65 <= code <= 90) or (97 <= code <= 122):  # ASCII A-Z / a-z
        return True
    if (
        0x0600 <= code <= 0x06FF
        or 0x0750 <= code <= 0x077F
        or 0x08A0 <= code <= 0x08FF
        or 0xFB50 <= code <= 0xFDFF
        or 0xFE70 <= code <= 0xFEFF
    ):
        return True
    return False


def _has_foreign_script(text: str) -> bool:
    """Return True if text contains letters outside Arabic and English (e.g. CJK, Cyrillic, Hindi, Turkish)."""
    for ch in text or "":
        if ch.isalpha() and not _is_ar_or_en_letter(ch):
            return True
    return False


def _resolve_stt_language(explicit_language: str | None = None) -> str | None:
    """Return forced ISO-639-1 language ('ar'/'en') or None for bilingual AR/EN auto-detect.

    Priority: explicit argument -> SQLite `stt_language` preference -> `GENO_STT_LANGUAGE` env -> 'auto'.
    """
    raw = (explicit_language or "").strip().lower()
    if not raw:
        try:
            from database.db_manager import DatabaseManager
            from database.user_preference import UserPreferenceManager

            if not DatabaseManager.is_connected():
                DatabaseManager.connect()
            raw = (UserPreferenceManager.get_value("stt_language", "") or "").strip().lower()
        except Exception:
            raw = ""
    if not raw:
        raw = (os.getenv("GENO_STT_LANGUAGE") or "auto").strip().lower()
    if not raw or raw in ("auto", "bilingual", "both", "ar-en", "en-ar"):
        return None
    if raw in ("en", "english"):
        return "en"
    if raw in ("ar", "arabic"):
        return "ar"
    return raw

# Common Whisper hallucinations produced on silent or low-energy Arabic/English clips
_HALLUCINATION_PATTERNS = ()


def _wav_has_speech(path_file: str, *, min_rms: float = 20.0, min_peak: int = 80) -> bool:
    """Gentle digital-silence check so dead-silent WAVs skip Groq without ever dropping quiet mics."""
    try:
        with wave.open(path_file, "rb") as wf:
            if wf.getsampwidth() != 2 or wf.getnframes() == 0:
                return True
            raw = wf.readframes(wf.getnframes())
        samples = array.array("h")
        samples.frombytes(raw)
        if not samples:
            return False
        peak = max(abs(s) for s in samples)
        if peak < min_peak:
            return False
        rms = math.sqrt(sum(s * s for s in samples) / len(samples))
        return rms >= min_rms
    except Exception:
        return True


def _is_whisper_hallucination(text: str, prompt: str = "") -> bool:
    cleaned = re.sub(r"[\s\.,!؟،\-_\"'()\[\]]+", " ", (text or "")).strip().lower()
    if not cleaned or len(cleaned) < 2:
        return True
    for pat in _HALLUCINATION_PATTERNS:
        if pat in cleaned:
            return True
    # Reject if Whisper echoed a big chunk of the conditioning prompt verbatim
    if prompt:
        norm_prompt = re.sub(r"[\s\.,!؟،\-_\"'()\[\]]+", " ", prompt).strip().lower()
        if len(cleaned) >= 12 and cleaned in norm_prompt:
            return True
    return False


# ---------------------- speech to text -----------------------------------
_offline_whisper_model = None


def _get_offline_whisper_model():
    """Lazy-load Faster-Whisper `turbo` (`device='cpu'`, `compute_type='int8'`) strictly from local cache."""
    global _offline_whisper_model
    if _offline_whisper_model is None:
        from faster_whisper import WhisperModel
        from local_models import WHISPER_MODEL_ID

        _offline_whisper_model = WhisperModel(
            WHISPER_MODEL_ID,
            device="cpu",
            compute_type="int8",
            local_files_only=True,
        )
    return _offline_whisper_model


def _load_wav_float32_16k(path_file: str):
    """Read a PCM WAV file directly into a 16 kHz mono float32 numpy array (bypasses PyAV)."""
    import numpy as np

    with wave.open(path_file, "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if framerate != 16000 and len(audio) > 1:
        target_len = max(1, int(round(len(audio) * 16000.0 / float(framerate))))
        x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)

    return np.ascontiguousarray(audio, dtype=np.float32)


def _extract_offline_text(segments, stt_prompt: str) -> str:
    kept_texts = []
    for seg in segments:
        no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        avg_logprob = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
        comp_ratio = float(getattr(seg, "compression_ratio", 1.0) or 1.0)
        seg_text = str(getattr(seg, "text", "") or "").strip()
        if no_speech >= 0.88 or avg_logprob <= -2.2 or comp_ratio >= 3.0:
            continue
        if seg_text and not _is_whisper_hallucination(seg_text, stt_prompt):
            kept_texts.append(seg_text)
    final_text = " ".join(kept_texts).strip()
    if _is_whisper_hallucination(final_text, stt_prompt):
        return ""
    return final_text


def _transcribe_offline(path_file: str, stt_prompt: str, stt_language: str | None = None) -> str:
    model = _get_offline_whisper_model()
    audio_input = _load_wav_float32_16k(path_file) if str(path_file).lower().endswith(".wav") else path_file

    def _run(lang: str | None):
        segs, info = model.transcribe(
            audio_input,
            language=lang,
            initial_prompt=stt_prompt or None,
            vad_filter=True,
            temperature=0.0,
        )
        return list(segs), info

    segments, info = _run(stt_language)
    final_text = _extract_offline_text(segments, stt_prompt)
    detected_lang = str(getattr(info, "language", "") or "").strip().lower()

    if stt_language is None and (
        (detected_lang and detected_lang not in _ALLOWED_STT_LANGS)
        or _has_foreign_script(final_text)
    ):
        # Strictly restrict output to Arabic or English using Faster-Whisper's language probabilities
        if detected_lang in _ARABIC_CONFUSED_LANGS:
            best_lang = "ar"
        else:
            probs = dict(getattr(info, "all_language_probs", None) or [])
            ar_p = float(probs.get("ar", 0.0) or 0.0)
            en_p = float(probs.get("en", 0.0) or 0.0)
            best_lang = "en" if en_p > ar_p else "ar"
        segments, _info = _run(best_lang)
        final_text = _extract_offline_text(segments, stt_prompt)

    return final_text


def _call_whisper_api(client, model_name: str, path_file: str, stt_prompt: str, lang: str | None):
    with open(path_file, "rb") as audio_file:
        kwargs = {
            "file": audio_file,
            "model": model_name,
            "response_format": "verbose_json",
            "temperature": 0.0,
        }
        if lang:
            kwargs["language"] = lang
        if stt_prompt:
            kwargs["prompt"] = stt_prompt
        return client.audio.transcriptions.create(**kwargs)


def _call_groq_whisper(client, path_file: str, stt_prompt: str, lang: str | None):
    return _call_whisper_api(client, "whisper-large-v3", path_file, stt_prompt, lang)


def _extract_groq_text_and_score(transcription, stt_prompt: str) -> tuple[str, float]:
    """Extract filtered text and an average confidence score from a Groq verbose_json response."""
    segments = getattr(transcription, "segments", None)
    if isinstance(segments, list) and segments:
        kept_texts = []
        scores = []
        for seg in segments:
            if isinstance(seg, dict):
                no_speech = float(seg.get("no_speech_prob", 0.0) or 0.0)
                avg_logprob = float(seg.get("avg_logprob", 0.0) or 0.0)
                comp_ratio = float(seg.get("compression_ratio", 1.0) or 1.0)
                seg_text = str(seg.get("text", "") or "").strip()
            else:
                no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
                avg_logprob = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
                comp_ratio = float(getattr(seg, "compression_ratio", 1.0) or 1.0)
                seg_text = str(getattr(seg, "text", "") or "").strip()

            if no_speech >= 0.88 or avg_logprob <= -2.2 or comp_ratio >= 3.0:
                continue
            if seg_text and not _is_whisper_hallucination(seg_text, stt_prompt):
                kept_texts.append(seg_text)
                scores.append(avg_logprob - 2.0 * no_speech)
        final_text = " ".join(kept_texts).strip()
        avg_score = (sum(scores) / len(scores)) if scores else -999.0
    else:
        final_text = str(getattr(transcription, "text", "") or "").strip()
        avg_score = -1.0 if final_text else -999.0

    if _is_whisper_hallucination(final_text, stt_prompt):
        return "", -999.0
    if _has_foreign_script(final_text):
        avg_score -= 5.0
    return final_text, avg_score


def _transcribe_with_api_client(client, model_name: str, path_file: str, stt_prompt: str, stt_language: str | None) -> str:
    transcription = _call_whisper_api(client, model_name, path_file, stt_prompt, stt_language)
    final_text, _score = _extract_groq_text_and_score(transcription, stt_prompt)
    detected_lang = str(getattr(transcription, "language", "") or "").strip().lower()

    # Strictly restrict auto-detected output to Arabic or English ONLY.
    if stt_language is None and (
        (detected_lang and detected_lang not in _ALLOWED_STT_LANGS)
        or _has_foreign_script(final_text)
    ):
        if detected_lang in _ARABIC_CONFUSED_LANGS:
            ar_res = _call_whisper_api(client, model_name, path_file, stt_prompt, "ar")
            final_text, _ = _extract_groq_text_and_score(ar_res, stt_prompt)
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_ar = pool.submit(_call_whisper_api, client, model_name, path_file, stt_prompt, "ar")
                fut_en = pool.submit(_call_whisper_api, client, model_name, path_file, stt_prompt, "en")
                ar_text, ar_score = _extract_groq_text_and_score(fut_ar.result(), stt_prompt)
                en_text, en_score = _extract_groq_text_and_score(fut_en.result(), stt_prompt)

            if ar_text and not en_text:
                final_text = ar_text
            elif en_text and not ar_text:
                final_text = en_text
            else:
                final_text = en_text if en_score > ar_score else ar_text

    return final_text


def _transcribe_deepgram(
    api_key: str,
    model_name: str,
    path_file: str,
    stt_language: str | None = None,
) -> str:
    """Transcribe audio via Deepgram `/v1/listen` REST API (zero extra dependencies)."""
    import httpx

    params: dict[str, str] = {
        "model": (model_name or "nova-3").strip(),
        "smart_format": "true",
    }
    if stt_language in ("ar", "en"):
        params["language"] = stt_language
    else:
        params["detect_language"] = "true"

    mime = "audio/wav" if str(path_file).lower().endswith(".wav") else "audio/mpeg"
    with open(path_file, "rb") as f:
        audio_bytes = f.read()

    with httpx.Client(timeout=30.0) as client:
        resp = client.post(
            "https://api.deepgram.com/v1/listen",
            params=params,
            content=audio_bytes,
            headers={
                "Authorization": f"Token {api_key}",
                "Content-Type": mime,
            },
        )
        resp.raise_for_status()
        data = resp.json()

    channels = ((data or {}).get("results") or {}).get("channels") or []
    if not channels:
        return ""
    alts = (channels[0] or {}).get("alternatives") or []
    if not alts:
        return ""
    return str((alts[0] or {}).get("transcript") or "").strip()


def sound_to_text(path_file, *, process_offline: bool = False, language: str | None = None):
    if not _wav_has_speech(path_file):
        return ""

    stt_prompt = os.getenv("GENO_STT_PROMPT", DEFAULT_STT_PROMPT).strip()
    stt_language = _resolve_stt_language(language)

    from local_models import is_whisper_turbo_installed

    whisper_local_ok = is_whisper_turbo_installed()

    # 1. Explicit Offline Whisper toggle
    if process_offline and whisper_local_ok:
        return _transcribe_offline(path_file, stt_prompt, stt_language=stt_language)

    ai_mode = _get_active_ai_mode()

    # 2. Subscription mode (GENO Free / GENO Echo) -> Apps Script `transcribe`
    if ai_mode == "subscription":
        try:
            from backend_client import get_auth_session, transcribe_via_backend

            if get_auth_session():
                ok_tr, tr_text, _tr_err = transcribe_via_backend(
                    path_file,
                    language=stt_language,
                )
                if ok_tr:
                    return "" if _is_whisper_hallucination(tr_text, stt_prompt) else tr_text
        except Exception:
            pass

    # 3. Local Ollama mode prefers Offline Whisper first
    if ai_mode == "local" and whisper_local_ok:
        return _transcribe_offline(path_file, stt_prompt, stt_language=stt_language)

    # 4. User's explicitly selected Cloud STT provider + model (Settings -> AI Providers -> Speech to text)
    stt_provider, stt_model = _get_active_stt_config()
    if stt_provider == "Deepgram":
        dg_key = _get_deepgram_api_key()
        if dg_key:
            return _transcribe_deepgram(dg_key, stt_model, path_file, stt_language)
    elif stt_provider == "OpenAI":
        openai_key = _get_openai_api_key()
        if openai_key:
            return _transcribe_with_api_client(
                _get_openai_client(openai_key),
                stt_model or "whisper-1",
                path_file,
                stt_prompt,
                stt_language,
            )
    elif stt_provider == "Groq":
        groq_key = _get_groq_api_key()
        if groq_key:
            return _transcribe_with_api_client(
                _get_groq_client(groq_key),
                stt_model or "whisper-large-v3-turbo",
                path_file,
                stt_prompt,
                stt_language,
            )

    # 5. Fallback across any other configured Cloud STT key (Groq -> OpenAI -> Deepgram)
    groq_key = _get_groq_api_key()
    if groq_key:
        return _transcribe_with_api_client(
            _get_groq_client(groq_key),
            "whisper-large-v3-turbo",
            path_file,
            stt_prompt,
            stt_language,
        )

    openai_key = _get_openai_api_key()
    if openai_key:
        return _transcribe_with_api_client(
            _get_openai_client(openai_key),
            "whisper-1",
            path_file,
            stt_prompt,
            stt_language,
        )

    dg_key = _get_deepgram_api_key()
    if dg_key:
        return _transcribe_deepgram(dg_key, "nova-3", path_file, stt_language)

    # 6. Automatic fallback to Offline Whisper Turbo if downloaded on disk
    if whisper_local_ok:
        return _transcribe_offline(path_file, stt_prompt, stt_language=stt_language)

    raise STTNotConfiguredError(
        "لا توجد خدمة لتحويل الصوت لنص حالياً أضف مفتاح Speech to text في Settings AI Providers "
        "أو نزّل Offline Whisper من كارت System"
    )


# ------------------------ text to speech ---------------------------------
# edge-tts supports `rate` (+/-%) and `pitch` (+/-Hz) natively (SSML express-as
# emotional styles are not supported by Microsoft's free Edge TTS endpoint).
_VOICE_STYLE_PRESETS = {
    "calm": {"pitch": -20, "rate_offset": -6},
    "clear": {"pitch": 6, "rate_offset": 0},
    "warm": {"pitch": -6, "rate_offset": 0},
}

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_ARABIC_VOICES = (
    "ar-EG-ShakirNeural",
    "ar-SA-HamedNeural",
    "ar-AE-HamdanNeural",
    "ar-EG-SalmaNeural",
)
_ENGLISH_VOICES = (
    "en-US-AndrewMultilingualNeural",
    "en-US-GuyNeural",
    "en-US-AriaNeural",
)


def _is_arabic_tts(text: str, language: str) -> bool:
    """Route to Arabic voices whenever text contains Arabic script (or language is Arabic)."""
    if text and _ARABIC_CHAR_RE.search(text):
        return True
    return not str(language or "").startswith(("e", "E"))


def build_tts_params(
    language: str,
    *,
    voice_style: str = "Calm",
    speaking_speed: int = 45,
    text: str = "",
) -> dict:
    """Compute edge-tts `(voice, rate, pitch)` from GENO system preferences."""
    is_ar = _is_arabic_tts(text, language)
    voice = _ARABIC_VOICES[0] if is_ar else _ENGLISH_VOICES[0]

    preset = _VOICE_STYLE_PRESETS.get(str(voice_style or "Calm").strip().lower(), _VOICE_STYLE_PRESETS["calm"])
    try:
        speed_clamped = max(0, min(100, int(round(float(speaking_speed)))))
    except (TypeError, ValueError):
        speed_clamped = 45

    # Map 0..100 -> -45%..+45%, then apply subtle style offset and clamp safely
    base_rate = int(round((speed_clamped - 50) * 0.9))
    total_rate = max(-50, min(60, base_rate + preset["rate_offset"]))
    pitch_hz = preset["pitch"]

    return {
        "voice": voice,
        "rate": f"{total_rate:+d}%",
        "pitch": f"{pitch_hz:+d}Hz",
        "fallback_voices": _ARABIC_VOICES[1:] if is_ar else _ENGLISH_VOICES[1:],
    }


_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|www\.)[^)]+\)", re.IGNORECASE)
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_SPEECH_STRIP_RE = re.compile(r"[^\w\s\u064B-\u065F\u0670]|_")


def sanitize_for_speech(text: str) -> str:
    """Strip URLs, markdown links, punctuation, and symbols so TTS sounds natural."""
    cleaned = str(text or "")
    # Keep visible text of markdown links, drop the URL
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    # Remove any bare URLs
    cleaned = _URL_RE.sub(" ", cleaned)
    # Remove all punctuation, brackets, quotes, underscores, and symbols (preserve letters, digits, Arabic Tashkeel)
    cleaned = _SPEECH_STRIP_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


async def say(
    text: str,
    language: str,
    *,
    voice_style: str = "Calm",
    speaking_speed: int = 45,
) -> str:
    import asyncio

    clean_text = sanitize_for_speech(text) or (text or "").strip()
    if not clean_text:
        raise ValueError("Cannot synthesize empty text.")

    params = build_tts_params(
        language,
        voice_style=voice_style,
        speaking_speed=speaking_speed,
        text=clean_text,
    )
    output_file = str(get_cache_dir(create=True) / "audio.mp3")
    tmp_file = f"{output_file}.tmp"

    # Try primary voice ONCE with tight timeout, then immediately fall back to
    # reliable alternative voices (handles Microsoft Edge TTS's intermittent
    # NoAudioReceived / slow stalls on `ar-EG-ShakirNeural` without 20s+ delays).
    # Scale timeout smoothly for longer sentences so valid long replies never hit TimeoutError.
    extra_s = min(16.0, len(clean_text) / 110.0)
    primary_t = round(7.0 + extra_s, 1)
    fallback_t = round(8.0 + extra_s, 1)

    attempts = [
        {"voice": params["voice"], "rate": params["rate"], "pitch": params["pitch"], "timeout": primary_t},
    ]
    for fb_voice in params["fallback_voices"]:
        attempts.append({"voice": fb_voice, "rate": params["rate"], "pitch": "+0Hz", "timeout": fallback_t})
    attempts.append({"voice": params["fallback_voices"][0], "rate": "+0%", "pitch": "+0Hz", "timeout": fallback_t})

    last_exc = None
    for cfg in attempts:
        try:
            t_lim = float(cfg["timeout"])
            tts = edge_tts.Communicate(
                clean_text,
                cfg["voice"],
                rate=cfg["rate"],
                pitch=cfg["pitch"],
                connect_timeout=5,
                receive_timeout=int(t_lim),
            )
            await asyncio.wait_for(tts.save(tmp_file), timeout=t_lim + 1.0)
            if os.path.isfile(tmp_file) and os.path.getsize(tmp_file) > 0:
                os.replace(tmp_file, output_file)
                return output_file
        except Exception as exc:
            last_exc = exc
            try:
                if os.path.exists(tmp_file):
                    os.remove(tmp_file)
            except OSError:
                pass
            continue

    if last_exc is not None:
        raise last_exc
    return output_file


# ------------------------ audio cleanup ----------------------------------
def delete_audio(path_file):
    if os.path.exists(path_file):
        os.remove(path_file)
