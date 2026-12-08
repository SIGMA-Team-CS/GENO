"""Configuration loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional
from dotenv import load_dotenv

from paths import PROJECT_ROOT, get_config_dir

OPENROUTER_BASE_URL = "https://api.groq.com/openai/v1"


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = "https://api.groq.com/openai/v1"
    model: str = "openai/gpt-oss-120b"
    api_key: str = ""
    temperature: float = 0.0
    timeout: float = 20.0
    max_tokens: int = 1200
    reasoning_effort: Optional[str] = "low"


@dataclass(frozen=True)
class AgentConfig:
    command_timeout: float = 8.0
    confirm_timeout: float = 8.0
    confirm_destructive: bool = True
    tts: bool = True
    log_level: str = "INFO"


@dataclass(frozen=True)
class TTSConfig:
    provider: str = "tiny_voca"
    voice: str = "arcs_female"
    fallback_to_edge: bool = True
    model_dir: str = ""
    device: str = "cpu"
    local_files_only: bool = False


@dataclass(frozen=True)
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)


def load_env_file(path: Optional[Path] = None) -> None:
    """Load KEY=VALUE pairs from a .env file without overriding existing variables."""

    candidates = [path] if path is not None else [get_config_dir() / ".env", PROJECT_ROOT / ".env"]
    env_path = next((p for p in candidates if p is not None and p.is_file()), None)

    if env_path is None:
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
    """Build a Config from environment variables."""

    if env is None:
        load_env_file()
        example_env = PROJECT_ROOT / ".env.example"
        if example_env.is_file():
            load_dotenv(example_env)
        env = os.environ
    api_key = (
        os.getenv("GENO_LLM_API_KEY")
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

    raw_reasoning_effort = env.get(
        "GENO_LLM_REASONING_EFFORT",
        LLMConfig.reasoning_effort or "",
    ).strip().lower()

    llm = LLMConfig(
        base_url=base_url,
        model=env.get("GENO_LLM_MODEL", LLMConfig.model),
        api_key=api_key,
        temperature=_get_float(env, "GENO_LLM_TEMPERATURE", 0.0),
        timeout=_get_float(env, "GENO_LLM_TIMEOUT", 20.0),
        max_tokens=_get_int(env, "GENO_LLM_MAX_TOKENS", 1200),
        reasoning_effort=raw_reasoning_effort or None,
    )

    agent = AgentConfig(
        command_timeout=_get_float(env, "GENO_COMMAND_TIMEOUT", 8.0),
        confirm_timeout=_get_float(env, "GENO_CONFIRM_TIMEOUT", 8.0),
        confirm_destructive=_get_bool(
            env, "GENO_CONFIRM_DESTRUCTIVE", True
        ),
        tts=_get_bool(env, "GENO_TTS", True),
        log_level=env.get("GENO_LOG_LEVEL", "INFO").upper(),
    )

    raw_tts_provider = env.get("GENO_TTS_PROVIDER", TTSConfig.provider).strip().lower()
    if raw_tts_provider in ("tiny-voca", "tinyvoca", "local"):
        raw_tts_provider = "tiny_voca"
    elif raw_tts_provider in ("edge-tts", "edge_tts", "edgetts", "cloud"):
        raw_tts_provider = "edge"
    elif raw_tts_provider not in ("tiny_voca", "edge"):
        raw_tts_provider = TTSConfig.provider

    raw_tts_voice = env.get("GENO_TINY_VOCA_VOICE", TTSConfig.voice).strip()
    if raw_tts_voice not in ("arcs_female", "arcs_male"):
        raw_tts_voice = TTSConfig.voice

    tts_cfg = TTSConfig(
        provider=raw_tts_provider,
        voice=raw_tts_voice,
        fallback_to_edge=_get_bool(env, "GENO_TTS_FALLBACK", True),
        model_dir=env.get("GENO_TINY_VOCA_MODEL_DIR", "").strip(),
        device=env.get("GENO_TINY_VOCA_DEVICE", "cpu").strip() or "cpu",
        local_files_only=_get_bool(env, "GENO_TINY_VOCA_LOCAL_ONLY", False),
    )

    return Config(llm=llm, agent=agent, tts=tts_cfg)
load_config()