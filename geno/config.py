"""Configuration loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "vosk-model-small-en-us-0.15"

# Vosk's small model often mishears "Geno", so a few phonetic variants are accepted.
DEFAULT_WAKE_WORDS: Tuple[str, ...] = (
    "hey geno",
    "hey gino",
    "hey jeno",
    "hey jenno",
    "hey geeno",
    "ok geno",
    "okay geno",
    "ok gino",
    "okay gino",
    "hey you know",
    "hey jean",
    "hey gene",
    "hey dino",
    "hey gina",
    "hey general",
    "he know",
    "he no",
    "hey no",
    "hey know",
    "geno",
    "gino",
)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass(frozen=True)
class AudioConfig:
    rate: int = 16000
    blocksize: int = 8000
    noise_profile_seconds: float = 2.0
    prop_decrease: float = 0.8
    model_path: str = str(DEFAULT_MODEL_PATH)


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    api_key: str = ""
    temperature: float = 0.0
    timeout: float = 20.0
    max_tokens: int = 200


@dataclass(frozen=True)
class AgentConfig:
    wake_words: Tuple[str, ...] = DEFAULT_WAKE_WORDS
    command_timeout: float = 8.0
    confirm_timeout: float = 8.0
    confirm_destructive: bool = True
    tts: bool = True
    log_level: str = "INFO"


@dataclass(frozen=True)
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)


def load_env_file(path: Optional[Path] = None) -> None:
    """Load KEY=VALUE pairs from a .env file without overriding existing variables."""
    env_path = path or (PROJECT_ROOT / ".env")
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _get_bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    value = env.get(key)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_float(env: Mapping[str, str], key: str, default: float) -> float:
    try:
        return float(env[key]) if key in env else default
    except ValueError:
        return default


def _get_int(env: Mapping[str, str], key: str, default: int) -> int:
    try:
        return int(env[key]) if key in env else default
    except ValueError:
        return default


def load_config(env: Optional[Mapping[str, str]] = None) -> Config:
    """Build a Config from the environment (loads .env first when env is not given)."""
    if env is None:
        load_env_file()
        env = os.environ

    audio = AudioConfig(
        model_path=env.get("GENO_VOSK_MODEL", str(DEFAULT_MODEL_PATH)),
        noise_profile_seconds=_get_float(env, "GENO_NOISE_SECONDS", 2.0),
        prop_decrease=_get_float(env, "GENO_NOISE_PROP_DECREASE", 0.8),
    )

    api_key = (
        env.get("GENO_LLM_API_KEY")
        or env.get("OPENROUTER_API_KEY")
        or env.get("OPENAI_API_KEY", "")
    ).strip()
    raw_base_url = env.get("GENO_LLM_BASE_URL", "").strip()
    if raw_base_url:
        base_url = raw_base_url
    elif api_key.startswith("sk-or-"):
        base_url = OPENROUTER_BASE_URL
    else:
        base_url = LLMConfig.base_url

    llm = LLMConfig(
        base_url=base_url,
        model=env.get("GENO_LLM_MODEL", LLMConfig.model),
        api_key=api_key,
        temperature=_get_float(env, "GENO_LLM_TEMPERATURE", 0.0),
        timeout=_get_float(env, "GENO_LLM_TIMEOUT", 20.0),
        max_tokens=_get_int(env, "GENO_LLM_MAX_TOKENS", 200),
    )

    wake_raw = env.get("GENO_WAKE_WORDS", "")
    wake_words = tuple(w.strip().lower() for w in wake_raw.split(",") if w.strip())
    agent = AgentConfig(
        wake_words=wake_words or DEFAULT_WAKE_WORDS,
        command_timeout=_get_float(env, "GENO_COMMAND_TIMEOUT", 8.0),
        confirm_timeout=_get_float(env, "GENO_CONFIRM_TIMEOUT", 8.0),
        confirm_destructive=_get_bool(env, "GENO_CONFIRM_DESTRUCTIVE", True),
        tts=_get_bool(env, "GENO_TTS", True),
        log_level=env.get("GENO_LOG_LEVEL", "INFO").upper(),
    )
    return Config(audio=audio, llm=llm, agent=agent)
