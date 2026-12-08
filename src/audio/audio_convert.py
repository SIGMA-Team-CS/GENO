from groq import Groq
from dotenv import load_dotenv
import edge_tts
import array
import difflib
import io
import math
import os
import re
import unicodedata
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
        return (UserPreferenceManager.get_value("ai_mode", "subscription") or "subscription").strip().lower()
    except Exception:
        return "subscription"


def _get_active_stt_mode() -> str:
    """Resolve active voice processing mode (`subscription` | `cloud` | `local`)."""
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        raw = (UserPreferenceManager.get_value("stt_mode", "") or "").strip().lower()
        if raw in ("subscription", "cloud", "local"):
            return raw
        # Legacy migration if `process_offline` was enabled before `stt_mode` existed
        if (UserPreferenceManager.get_value("process_offline", "false") or "false").strip().lower() == "true":
            return "local"
        return "subscription"
    except Exception:
        return "subscription"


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
    if _get_active_stt_mode() == "subscription" or _get_active_ai_mode() == "subscription":
        try:
            from backend_client import get_auth_session

            if get_auth_session():
                return True
        except Exception:
            pass
    try:
        from device_identity import get_prelogin_token

        if get_prelogin_token():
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


DEFAULT_STT_PROMPT_EN = (
    "Geno, open, close, play, pause, search, click, Chrome, Firefox, YouTube, Settings, Calculator, "
    "volume, brightness, Wi-Fi, Bluetooth, reminder, screenshot, yes, no."
)
DEFAULT_STT_PROMPT_AR = (
    "جينو، افتح، اقفل، شغّل، وقّف، ابحث عن، اضغط على، جوجل كروم، فايرفوكس، يوتيوب، "
    "الإعدادات، الآلة الحاسبة، الصوت، السطوع، واي فاي، بلوتوث، تذكير، نعم، لا."
)
DEFAULT_STT_PROMPT = f"{DEFAULT_STT_PROMPT_EN} {DEFAULT_STT_PROMPT_AR}"

# High-confidence exact phrase / word corrections applied during STT post-processing
EXACT_CORRECTIONS: dict[str, str] = {}

# Common apps, platforms, and terms used for Whisper prompting & post-processing matching
REFERENCE_TERMS: list[str] = [
    "GENO",
    "YouTube",
    "Google",
    "WhatsApp",
    "Telegram",
    "Chrome",
    "Firefox",
    "Spotify",
    "Calculator",
    "Settings",
    "Facebook",
    "Instagram",
    "TikTok",
    "Gmail",
    "Maps",
    "Calendar",
    "Camera",
    "Bluetooth",
    "Wi-Fi",
    "Windows",
    "Linux",
]

# Common English words that share a Soundex code with a REFERENCE_TERM and must never be rewritten
_PHONETIC_PROTECTED_WORDS = frozenset({
    "cream", "crime", "crown", "crane", "links", "sitting", "setting", "giggle",
    "make", "move", "mail", "came", "come", "game", "same", "some", "name",
})


def prepare_audio_wav_16k_mono(
    path_file: str,
    min_duration_ms: int = 250,
) -> bytes | None:
    """Convert a WAV file to 16 kHz mono 16-bit PCM WAV bytes; return None if shorter than `min_duration_ms`."""
    if not path_file or not os.path.isfile(path_file):
        raise FileNotFoundError(f"Audio file not found: {path_file}")

    if str(path_file).lower().endswith(".wav"):
        import numpy as np

        audio_f32 = _load_wav_float32_16k(path_file)
        duration_ms = (len(audio_f32) / 16000.0) * 1000.0
        if duration_ms < min_duration_ms:
            return None

        pcm16 = np.clip(audio_f32 * 32767.0, -32768.0, 32767.0).astype("<i2")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm16.tobytes())
        return buf.getvalue()

    # Optional pydub fallback for non-WAV input files if installed
    try:
        from pydub import AudioSegment

        audio = AudioSegment.from_file(path_file).set_channels(1).set_frame_rate(16000).set_sample_width(2)
        if len(audio) < min_duration_ms:
            return None
        buf = io.BytesIO()
        audio.export(buf, format="wav")
        return buf.getvalue()
    except Exception:
        with open(path_file, "rb") as f:
            data = f.read()
        return data or None


# ---------------------- STT text post-processing -------------------------

def _normalize_arabic(word: str) -> str:
    word = unicodedata.normalize("NFKC", word)
    word = re.sub(r"[\u064B-\u065F\u0670]", "", word)
    word = word.replace("ـ", "")
    for pattern, replacement in (
        (r"[أإآٱ]", "ا"),
        (r"ى", "ي"),
        (r"ؤ", "و"),
        (r"ئ", "ي"),
    ):
        word = re.sub(pattern, replacement, word)
    word = re.sub(r"(.)\1{2,}", r"\1\1", word)
    return word


def _arabic_phonetic_key(word: str) -> str:
    """Phonetic key for Arabic matching only (never alters original text directly)."""
    word = _normalize_arabic(word)
    for pattern, replacement in (
        (r"[ثسص]", "س"),
        (r"[ذزظ]", "ز"),
        (r"[ضد]", "د"),
        (r"[طت]", "ت"),
        (r"[غق]", "ق"),
    ):
        word = re.sub(pattern, replacement, word)
    return re.sub(r"(.)\1+", r"\1", word)


def _english_phonetic_key(word: str) -> str:
    word = re.sub(r"[^a-zA-Z0-9]", "", word.lower())
    if not word:
        return ""
    word = word.replace("ph", "f").replace("ck", "k").replace("qu", "kw")
    word = re.sub(r"gh(?=[aeiou]|$)", "", word)
    first_char = word[0]
    rest = word[1:]
    soundex_map = str.maketrans({
        "b": "1", "f": "1", "p": "1", "v": "1",
        "c": "2", "g": "2", "j": "2", "k": "2",
        "q": "2", "s": "2", "x": "2", "z": "2",
        "d": "3", "t": "3",
        "l": "4",
        "m": "5", "n": "5",
        "r": "6",
    })
    previous_code = first_char.translate(soundex_map)
    coded = []
    for char in rest:
        if char in "aeiouyhw":
            previous_code = ""
            continue
        code = char.translate(soundex_map)
        if code and code != previous_code:
            coded.append(code)
        previous_code = code
    return first_char + "".join(coded[:3]).ljust(3, "0")


def _is_safe_candidate_match(core: str, candidate: str) -> bool:
    if len(core) < 3 or len(candidate) < 3:
        return False
    if bool(re.search(r"\d", core)) != bool(re.search(r"\d", candidate)):
        return False
    max_length = max(len(core), len(candidate))
    allowed_difference = max(2, int(max_length * 0.35))
    return abs(len(core) - len(candidate)) <= allowed_difference


def _get_token_language(text: str) -> str | None:
    if re.search(r"[\u0600-\u06FF]", text):
        return "ar"
    if re.search(r"[a-zA-Z]", text):
        return "en"
    return None


def _get_candidates(custom_terms: list[str] | None = None) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()
    for term in (custom_terms or []) + REFERENCE_TERMS:
        if not isinstance(term, str):
            continue
        term = term.strip()
        if not term:
            continue
        key = term.casefold()
        if key not in seen:
            seen.add(key)
            candidates.append(term)
    return candidates


def _build_whisper_prompt(
    base_prompt: str | None = None,
    custom_terms: list[str] | None = None,
    language: str | None = None,
) -> str:
    """Build a language-clean Whisper conditioning prompt so forced EN/AR never leaks the opposite script."""
    base = (base_prompt or "").strip()
    lang = (language or "").strip().lower()
    if lang == "ar":
        # Strictly Arabic-only prompt: appending English REFERENCE_TERMS biases Whisper to transcribe Arabic as English!
        ar_custom = [t for t in (custom_terms or []) if _get_token_language(t) == "ar" and t.casefold() not in base.casefold()]
        return " | ".join([p for p in (base, ", ".join(ar_custom[:15])) if p])
    if lang == "en":
        # Strictly English-only prompt: zero Arabic tokens so Whisper never transcribes English speech as Arabic!
        base_lower = base.casefold()
        en_terms = [
            t for t in _get_candidates(custom_terms)[:25]
            if _get_token_language(t) != "ar" and t.casefold() not in base_lower
        ]
        return " | ".join([p for p in (base, ", ".join(en_terms)) if p])

    base_lower = base.casefold()
    extra_terms = [t for t in _get_candidates(custom_terms)[:25] if t.casefold() not in base_lower]
    parts: list[str] = []
    if base:
        parts.append(base)
    if extra_terms:
        parts.append(", ".join(extra_terms))
    return " | ".join(parts)


def _replace_phrases(text: str, corrections: dict[str, str]) -> str:
    phrases = sorted(
        ((key, value) for key, value in corrections.items() if " " in key.strip()),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    updated = text
    for phrase, replacement in phrases:
        phrase_pattern = r"\s+".join(re.escape(part) for part in phrase.split())
        pattern = rf"(?<!\w){phrase_pattern}(?!\w)"
        updated = re.sub(pattern, lambda _: replacement, updated, flags=re.IGNORECASE)
    return updated


def _correct_token(
    token: str,
    correction_map: dict[str, str],
    candidates: list[str],
    cutoff: float = 0.92,
    phonetic_cutoff: float = 0.88,
) -> str:
    match = re.match(
        r"^([^\w]*)([\w\u0600-\u06FF]+(?:[-'][\w\u0600-\u06FF]+)*)([^\w]*)$",
        token,
        flags=re.UNICODE,
    )
    if not match:
        return token
    prefix, core, suffix = match.groups()
    if not core:
        return token

    # 1. Exact correction
    exact = correction_map.get(core.casefold())
    if exact is not None:
        return f"{prefix}{exact}{suffix}"

    language = _get_token_language(core)
    if not language:
        return token

    language_candidates = [
        candidate
        for candidate in candidates
        if _get_token_language(candidate) == language and " " not in candidate
    ]
    if not language_candidates:
        return token

    # 2. High-confidence spelling similarity
    if language == "ar":
        comparison_core = _normalize_arabic(core)
        candidate_map = {_normalize_arabic(c): c for c in language_candidates}
    else:
        comparison_core = core.casefold()
        candidate_map = {c.casefold(): c for c in language_candidates}

    safe_keys = [
        key for key, candidate in candidate_map.items() if _is_safe_candidate_match(core, candidate)
    ]
    if safe_keys:
        matches = difflib.get_close_matches(comparison_core, safe_keys, n=1, cutoff=cutoff)
        if matches:
            return f"{prefix}{candidate_map[matches[0]]}{suffix}"

    # 3. Phonetic matching (guarded with spelling ratio >= 0.72 so common English words aren't hijacked)
    if language == "en" and core.casefold() in _PHONETIC_PROTECTED_WORDS:
        return token

    phonetic_fn = _arabic_phonetic_key if language == "ar" else _english_phonetic_key
    core_key = phonetic_fn(core)
    best_term = None
    best_score = 0.0

    for candidate in language_candidates:
        if not _is_safe_candidate_match(core, candidate):
            continue
        candidate_key = phonetic_fn(candidate)
        if not core_key or not candidate_key:
            continue
        cand_norm = _normalize_arabic(candidate) if language == "ar" else candidate.casefold()
        spelling_ratio = difflib.SequenceMatcher(None, comparison_core, cand_norm).ratio()
        if spelling_ratio < 0.72:
            continue
        score = difflib.SequenceMatcher(None, core_key, candidate_key).ratio()
        if score >= phonetic_cutoff and score > best_score:
            best_score = score
            best_term = candidate

    if best_term:
        return f"{prefix}{best_term}{suffix}"
    return token


def post_process_text(
    text: str,
    normalize_ar: bool = False,
    custom_terms: list[str] | None = None,
    cutoff: float = 0.92,
    phonetic_cutoff: float = 0.88,
) -> str:
    """Normalize STT output, apply phrase/spelling/phonetic corrections, and format punctuation."""
    if not text:
        return ""

    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = re.sub(r"[\u064B-\u065F\u0670]", "", cleaned)
    cleaned = cleaned.replace("ـ", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"([^\W\d_])\1{2,}", r"\1\1", cleaned, flags=re.UNICODE)
    # Whisper Auto mode sometimes transcribes Egyptian Arabic "إيه" at the end of an Arabic question as Latin "A"
    # (e.g. "أنا اسمي A" -> "أنا اسمي إيه؟")
    if re.search(r"[\u0600-\u06FF]", cleaned):
        cleaned = re.sub(r"([\u0600-\u06FF])\s+[Aa]([؟?]?)$", r"\1 إيه\2", cleaned)

    correction_map = {key.casefold(): value for key, value in EXACT_CORRECTIONS.items()}
    candidates = _get_candidates(custom_terms)

    if EXACT_CORRECTIONS:
        cleaned = _replace_phrases(cleaned, EXACT_CORRECTIONS)

    tokens = cleaned.split(" ")
    corrected_tokens = [
        _correct_token(
            token,
            correction_map=correction_map,
            candidates=candidates,
            cutoff=cutoff,
            phonetic_cutoff=phonetic_cutoff,
        )
        for token in tokens
    ]
    result = " ".join(corrected_tokens)

    if normalize_ar:
        result = re.sub(r"[أإآٱ]", "ا", result)
        result = result.replace("ى", "ي")

    # Format punctuation without breaking decimals or times (e.g. 3.5 or 10:30)
    result = re.sub(r"\s+([،,.!?؟؛:])", r"\1", result)
    result = re.sub(r"(?<!\d)([،,.!?؟؛:])(?=\S)", r"\1 ", result)
    return result.strip()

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
    # Use greedy beam_size=1 on CPU for ~3x faster transcription with minimal quality impact
    is_cpu = str(getattr(getattr(model, "model", None), "device", "") or "").lower() == "cpu"
    beam_sz = 1 if is_cpu else 5

    def _run(lang: str | None):
        segs, info = model.transcribe(
            audio_input,
            language=lang,
            initial_prompt=stt_prompt or None,
            vad_filter=True,
            temperature=0.0,
            beam_size=beam_sz,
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


def _call_whisper_api(
    client,
    model_name: str,
    path_file: str,
    stt_prompt: str,
    lang: str | None,
    wav_bytes: bytes | None = None,
):
    kwargs = {
        "model": model_name,
        "response_format": "verbose_json",
        "temperature": 0.0,
    }
    if lang:
        kwargs["language"] = lang
    if stt_prompt:
        kwargs["prompt"] = stt_prompt
    if wav_bytes is not None:
        kwargs["file"] = ("audio.wav", wav_bytes)
        return client.audio.transcriptions.create(**kwargs)
    with open(path_file, "rb") as audio_file:
        kwargs["file"] = audio_file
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


def _transcribe_with_api_client(
    client,
    model_name: str,
    path_file: str,
    stt_prompt: str,
    stt_language: str | None,
    wav_bytes: bytes | None = None,
) -> str:
    transcription = _call_whisper_api(client, model_name, path_file, stt_prompt, stt_language, wav_bytes=wav_bytes)
    final_text, _score = _extract_groq_text_and_score(transcription, stt_prompt)
    detected_lang = str(getattr(transcription, "language", "") or "").strip().lower()

    # Enforce forced language strictly: if Whisper leaked the opposite script (e.g. Arabic when EN forced),
    # re-decode ONCE with an empty prompt so no conditioning bias can hijack the script.
    if stt_language == "en" and (
        bool(re.search(r"[\u0600-\u06FF]", final_text)) or _has_foreign_script(final_text)
    ):
        retry_res = _call_whisper_api(client, model_name, path_file, "", "en", wav_bytes=wav_bytes)
        retry_text, _ = _extract_groq_text_and_score(retry_res, "")
        if retry_text and not re.search(r"[\u0600-\u06FF]", retry_text):
            final_text = retry_text
    elif stt_language == "ar" and final_text and (
        (not re.search(r"[\u0600-\u06FF]", final_text) and len(final_text.split()) >= 2)
        or _has_foreign_script(final_text)
    ):
        retry_res = _call_whisper_api(client, model_name, path_file, "", "ar", wav_bytes=wav_bytes)
        retry_text, _ = _extract_groq_text_and_score(retry_res, "")
        if retry_text and re.search(r"[\u0600-\u06FF]", retry_text):
            final_text = retry_text

    # Strictly restrict auto-detected output to Arabic or English ONLY.
    if stt_language is None and (
        (detected_lang and detected_lang not in _ALLOWED_STT_LANGS)
        or _has_foreign_script(final_text)
    ):
        if detected_lang in _ARABIC_CONFUSED_LANGS:
            ar_res = _call_whisper_api(client, model_name, path_file, stt_prompt, "ar", wav_bytes=wav_bytes)
            final_text, _ = _extract_groq_text_and_score(ar_res, stt_prompt)
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_ar = pool.submit(_call_whisper_api, client, model_name, path_file, DEFAULT_STT_PROMPT_AR, "ar", wav_bytes)
                fut_en = pool.submit(_call_whisper_api, client, model_name, path_file, DEFAULT_STT_PROMPT_EN, "en", wav_bytes)
                ar_text, ar_score = _extract_groq_text_and_score(fut_ar.result(), DEFAULT_STT_PROMPT_AR)
                en_text, en_score = _extract_groq_text_and_score(fut_en.result(), DEFAULT_STT_PROMPT_EN)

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
    wav_bytes: bytes | None = None,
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

    if wav_bytes is not None:
        mime = "audio/wav"
        audio_bytes = wav_bytes
    else:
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


def sound_to_text(
    path_file,
    *,
    process_offline: bool = False,
    stt_mode: str | None = None,
    prelogin_mode: bool = False,
    language: str | None = None,
    prompt: str | None = None,
    custom_terms: list[str] | None = None,
    normalize_ar: bool = False,
    cutoff: float = 0.92,
    phonetic_cutoff: float = 0.88,
):
    if not _wav_has_speech(path_file):
        return ""

    wav_bytes = prepare_audio_wav_16k_mono(path_file)
    if not wav_bytes:
        return ""

    stt_language = _resolve_stt_language(language)
    if prompt is not None:
        base_prompt = prompt.strip()
    elif os.getenv("GENO_STT_PROMPT"):
        base_prompt = os.getenv("GENO_STT_PROMPT", "").strip()
    elif stt_language == "en":
        base_prompt = DEFAULT_STT_PROMPT_EN
    elif stt_language == "ar":
        base_prompt = DEFAULT_STT_PROMPT_AR
    else:
        base_prompt = DEFAULT_STT_PROMPT
    stt_prompt = _build_whisper_prompt(
        base_prompt=base_prompt,
        custom_terms=custom_terms,
        language=stt_language,
    )

    def _finish(raw_text: str) -> str:
        if not raw_text:
            return ""
        return post_process_text(
            raw_text,
            normalize_ar=normalize_ar,
            custom_terms=custom_terms,
            cutoff=cutoff,
            phonetic_cutoff=phonetic_cutoff,
        )

    from local_models import is_whisper_turbo_installed

    whisper_local_ok = is_whisper_turbo_installed()

    eff_stt_mode = (stt_mode or "").strip().lower()
    if eff_stt_mode not in ("subscription", "cloud", "local"):
        eff_stt_mode = "local" if process_offline else _get_active_stt_mode()

    # 0. Pre-login / Locked-Screen / Locked-Keyring fast transcription:
    #    - If user explicitly selected `local` mode -> use Local Whisper first, fallback to Membership.
    #    - Otherwise (default `subscription`/`cloud`) -> try fast Membership `prelogin_jwt` (~1s) FIRST
    #      so pre-login unlock doesn't stall 30-60s loading Whisper Turbo on cold CPU, falling back
    #      automatically to Local Whisper when offline!
    in_prelogin = bool(prelogin_mode)
    if not in_prelogin:
        try:
            from device_identity import is_keyring_locked_or_prelogin

            in_prelogin = is_keyring_locked_or_prelogin()
        except Exception:
            in_prelogin = False

    if in_prelogin:
        if (eff_stt_mode == "local" or process_offline) and whisper_local_ok:
            return _finish(_transcribe_offline(path_file, stt_prompt, stt_language=stt_language))
        try:
            from backend_client import transcribe_via_prelogin_backend

            ok_pre, pre_text, _pre_err = transcribe_via_prelogin_backend(
                path_file,
                language=stt_language,
            )
            if ok_pre:
                return "" if _is_whisper_hallucination(pre_text, stt_prompt) else _finish(pre_text)
        except Exception:
            pass
        if whisper_local_ok:
            return _finish(_transcribe_offline(path_file, stt_prompt, stt_language=stt_language))

    # 1. Explicit Local / Offline Whisper mode
    if (eff_stt_mode == "local" or process_offline) and whisper_local_ok:
        return _finish(_transcribe_offline(path_file, stt_prompt, stt_language=stt_language))

    ai_mode = _get_active_ai_mode()

    # 2. Membership / Subscription Voice mode (GENO Free / GENO Echo) -> Apps Script `transcribe`
    membership_quota_hit = False
    if eff_stt_mode == "subscription" or (eff_stt_mode != "cloud" and ai_mode == "subscription"):
        try:
            from backend_client import get_auth_session, transcribe_via_backend

            if get_auth_session():
                ok_tr, tr_text, tr_err = transcribe_via_backend(
                    path_file,
                    language=stt_language,
                )
                if ok_tr:
                    return "" if _is_whisper_hallucination(tr_text, stt_prompt) else _finish(tr_text)
                err_low = (tr_err or "").lower()
                if any(tok in err_low for tok in ("daily_limit_reached", "daily limit", "429", "quota")):
                    membership_quota_hit = True
        except Exception:
            pass

    if membership_quota_hit and eff_stt_mode == "subscription" and not whisper_local_ok:
        raise STTNotConfiguredError(
            "وصلت للحد اليومي للطلبات في باقتك الحالية. يمكنك الترقية إلى GENO Echo "
            "أو التحويل إلى On this device أو In the cloud من Settings Voice Processing."
        )

    # 3. Local Ollama mode prefers Offline Whisper when not explicitly set to Cloud
    if eff_stt_mode != "cloud" and ai_mode == "local" and whisper_local_ok:
        return _finish(_transcribe_offline(path_file, stt_prompt, stt_language=stt_language))

    # 4. User's explicitly selected Cloud STT provider + model (Settings -> AI Providers -> Speech to text)
    stt_provider, stt_model = _get_active_stt_config()
    if stt_provider == "Deepgram":
        dg_key = _get_deepgram_api_key()
        if dg_key:
            return _finish(_transcribe_deepgram(dg_key, stt_model, path_file, stt_language, wav_bytes=wav_bytes))
    elif stt_provider == "OpenAI":
        openai_key = _get_openai_api_key()
        if openai_key:
            return _finish(
                _transcribe_with_api_client(
                    _get_openai_client(openai_key),
                    stt_model or "whisper-1",
                    path_file,
                    stt_prompt,
                    stt_language,
                    wav_bytes=wav_bytes,
                )
            )
    elif stt_provider == "Groq":
        groq_key = _get_groq_api_key()
        if groq_key:
            return _finish(
                _transcribe_with_api_client(
                    _get_groq_client(groq_key),
                    stt_model or "whisper-large-v3-turbo",
                    path_file,
                    stt_prompt,
                    stt_language,
                    wav_bytes=wav_bytes,
                )
            )

    # 5. Fallback across any other configured Cloud STT key (Groq -> OpenAI -> Deepgram)
    groq_key = _get_groq_api_key()
    if groq_key:
        return _finish(
            _transcribe_with_api_client(
                _get_groq_client(groq_key),
                "whisper-large-v3-turbo",
                path_file,
                stt_prompt,
                stt_language,
                wav_bytes=wav_bytes,
            )
        )

    openai_key = _get_openai_api_key()
    if openai_key:
        return _finish(
            _transcribe_with_api_client(
                _get_openai_client(openai_key),
                "whisper-1",
                path_file,
                stt_prompt,
                stt_language,
                wav_bytes=wav_bytes,
            )
        )

    dg_key = _get_deepgram_api_key()
    if dg_key:
        return _finish(_transcribe_deepgram(dg_key, "nova-3", path_file, stt_language, wav_bytes=wav_bytes))

    # 6. Automatic fallback to Offline Whisper Turbo if downloaded on disk
    if whisper_local_ok:
        return _finish(_transcribe_offline(path_file, stt_prompt, stt_language=stt_language))

    if eff_stt_mode == "subscription":
        raise STTNotConfiguredError(
            "خدمة صوت Membership غير مفعلة لأنك غير مسجل الدخول سجّل الدخول من Account لتفعيل خطتك "
            "أو اختر In the cloud أو On this device من Settings Voice Processing"
        )

    raise STTNotConfiguredError(
        "لا توجد خدمة لتحويل الصوت لنص حالياً اختر Membership أو أضف مفتاح Speech to text في Settings Voice Processing "
        "أو نزّل Offline Whisper من On this device"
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


_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")


def _is_arabic_tts(text: str, language: str) -> bool:
    """Route to Arabic voices when text contains Arabic letters, English voices when text is Latin-only."""
    clean = str(text or "")
    if _ARABIC_LETTER_RE.search(clean):
        return True
    if _LATIN_LETTER_RE.search(clean):
        return False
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
