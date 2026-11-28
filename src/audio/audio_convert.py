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
_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = (
            os.getenv("GROQ_API_KEY")
            or os.getenv("GENO_LLM_API_KEY")
            or ""
        ).strip()
        if not api_key:
            raise RuntimeError(
                "Missing GROQ_API_KEY (or GENO_LLM_API_KEY) for Whisper speech-to-text."
            )
        _client = Groq(api_key=api_key)
    return _client


DEFAULT_STT_PROMPT = (
    "افتح، اقفل، جوجل كروم، فايرفوكس، يوتيوب، الإعدادات، اللغة، الآلة الحاسبة، "
    "ابحث عن، الصوت، السطوع، واي فاي، بلوتوث، تذكير، نعم، لا، Chrome، Firefox، YouTube."
)

# Common Whisper hallucinations produced on silent or low-energy Arabic/English clips
_HALLUCINATION_PATTERNS = (
    "اشتركوا في القناة",
    "اشترك في القناة",
    "شكرا للمشاهدة",
    "شكراً للمشاهدة",
    "شكرا على المشاهدة",
    "شكراً على المشاهدة",
    "ترجمة نانسي",
    "نانسي قنقر",
    "الترجمة:",
    "لا تنسوا الاشتراك",
    "لا تنسى الاشتراك",
    "ادعمونا بالاشتراك",
    "أوامر صوتية باللهجة المصرية",
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "subtitles by",
    "amara.org",
    "mbc",
)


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


def _transcribe_offline(path_file: str, stt_prompt: str) -> str:
    model = _get_offline_whisper_model()
    audio_input = _load_wav_float32_16k(path_file) if str(path_file).lower().endswith(".wav") else path_file
    segments, _info = model.transcribe(
        audio_input,
        language="ar",
        initial_prompt=stt_prompt or None,
        vad_filter=True,
        temperature=0.0,
    )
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


def sound_to_text(path_file, *, process_offline: bool = False):
    if not _wav_has_speech(path_file):
        return ""

    stt_prompt = os.getenv("GENO_STT_PROMPT", DEFAULT_STT_PROMPT).strip()

    if process_offline:
        from local_models import is_whisper_turbo_installed

        if is_whisper_turbo_installed():
            return _transcribe_offline(path_file, stt_prompt)

    client = _get_client()
    with open(path_file, "rb") as audio_file:
        kwargs = {
            "file": audio_file,
            "model": "whisper-large-v3",
            "response_format": "verbose_json",
            "language": "ar",
            "temperature": 0.0,
        }
        if stt_prompt:
            kwargs["prompt"] = stt_prompt
        transcription = client.audio.transcriptions.create(**kwargs)

    # Filter out low-confidence / high no_speech_prob segments returned by verbose_json
    segments = getattr(transcription, "segments", None)
    if isinstance(segments, list) and segments:
        kept_texts = []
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
        final_text = " ".join(kept_texts).strip()
    else:
        final_text = str(getattr(transcription, "text", "") or "").strip()

    if _is_whisper_hallucination(final_text, stt_prompt):
        return ""
    return final_text


# ------------------------ text to speech ---------------------------------
# edge-tts supports `rate` (+/-%) and `pitch` (+/-Hz) natively (SSML express-as
# emotional styles are not supported by Microsoft's free Edge TTS endpoint).
_VOICE_STYLE_PRESETS = {
    "calm": {"pitch": -18, "rate_offset": 0},
    "clear": {"pitch": 6, "rate_offset": 0},
    "warm": {"pitch": -6, "rate_offset": 0},
}


def build_tts_params(
    language: str,
    *,
    voice_style: str = "Calm",
    speaking_speed: int = 55,
) -> dict:
    """Compute edge-tts `(voice, rate, pitch)` from GENO system preferences."""
    if str(language or "").startswith(("e", "E")):
        voice = "en-US-AndrewMultilingualNeural"
    else:
        voice = "ar-EG-ShakirNeural"

    preset = _VOICE_STYLE_PRESETS.get(str(voice_style or "Calm").strip().lower(), _VOICE_STYLE_PRESETS["calm"])
    try:
        speed_clamped = max(0, min(100, int(round(float(speaking_speed)))))
    except (TypeError, ValueError):
        speed_clamped = 55

    # Map 0..100 -> -45%..+45%, then apply subtle style offset and clamp safely
    base_rate = int(round((speed_clamped - 50) * 0.9))
    total_rate = max(-50, min(60, base_rate + preset["rate_offset"]))
    pitch_hz = preset["pitch"]

    return {
        "voice": voice,
        "rate": f"{total_rate:+d}%",
        "pitch": f"{pitch_hz:+d}Hz",
    }


async def say(
    text: str,
    language: str,
    *,
    voice_style: str = "Calm",
    speaking_speed: int = 55,
) -> str:
    params = build_tts_params(
        language,
        voice_style=voice_style,
        speaking_speed=speaking_speed,
    )
    output_file = str(get_cache_dir(create=True) / "audio.mp3")

    # Try full style (rate + pitch); if Edge TTS rejects parameters on this voice/text
    # (e.g. mixed Arabic+English or unsupported pitch), fall back cleanly to rate-only then default.
    attempts = [
        {"voice": params["voice"], "rate": params["rate"], "pitch": params["pitch"]},
        {"voice": params["voice"], "rate": params["rate"], "pitch": "+0Hz"},
        {"voice": params["voice"], "rate": "+0%", "pitch": "+0Hz"},
    ]
    last_exc = None
    for cfg in attempts:
        try:
            tts = edge_tts.Communicate(
                text,
                cfg["voice"],
                rate=cfg["rate"],
                pitch=cfg["pitch"],
            )
            await tts.save(output_file)
            if os.path.isfile(output_file) and os.path.getsize(output_file) > 0:
                return output_file
        except Exception as exc:
            last_exc = exc
            continue

    if last_exc is not None:
        raise last_exc
    return output_file


# ------------------------ audio cleanup ----------------------------------
def delete_audio(path_file):
    if os.path.exists(path_file):
        os.remove(path_file)
