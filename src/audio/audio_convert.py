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
def sound_to_text(path_file):
    if not _wav_has_speech(path_file):
        return ""

    client = _get_client()
    stt_prompt = os.getenv("GENO_STT_PROMPT", DEFAULT_STT_PROMPT).strip()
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
async def say(text: str, language: str) -> str:
    if language.startswith(("e", "E")):
        voice = "en-US-AndrewMultilingualNeural"
    else:
        voice = "ar-EG-ShakirNeural"

    tts = edge_tts.Communicate(
        text,
        voice,
        rate="-10%",
        pitch="-20Hz",
    )

    output_file = str(get_cache_dir(create=True) / "audio.mp3")
    await tts.save(output_file)

    return output_file


# ------------------------ audio cleanup ----------------------------------
def delete_audio(path_file):
    if os.path.exists(path_file):
        os.remove(path_file)
