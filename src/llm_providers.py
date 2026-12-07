"""Catalog of OpenAI-compatible LLM providers and recommended models for GENO.

All listed providers expose an OpenAI-compatible Chat Completions endpoint, so
switching providers only requires updating `base_url`, `model`, and `api_key`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    base_url: str
    default_model: str
    supports_reasoning_effort: bool = False


PROVIDERS: Tuple[ProviderSpec, ...] = (
    ProviderSpec(
        name="Groq",
        base_url="https://api.groq.com/openai/v1",
        default_model="openai/gpt-oss-120b",
        supports_reasoning_effort=True,
    ),
    ProviderSpec(
        name="DeepSeek",
        base_url="https://api.deepseek.com",
        default_model="deepseek-chat",
        supports_reasoning_effort=False,
    ),
    ProviderSpec(
        name="Google Gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        default_model="gemini-3.1-flash-lite",
        supports_reasoning_effort=False,
    ),
    ProviderSpec(
        name="Mistral",
        base_url="https://api.mistral.ai/v1",
        default_model="mistral-small-latest",
        supports_reasoning_effort=False,
    ),
    ProviderSpec(
        name="Together AI",
        base_url="https://api.together.ai/v1",
        default_model="zai-org/GLM-5.3-Flash",
        supports_reasoning_effort=False,
    ),
    ProviderSpec(
        name="Fireworks AI",
        base_url="https://api.fireworks.ai/inference/v1",
        default_model="accounts/fireworks/models/glm-5-3-flash",
        supports_reasoning_effort=False,
    ),
    ProviderSpec(
        name="OpenAI",
        base_url="https://api.openai.com/v1",
        default_model="gpt-6-luna",
        supports_reasoning_effort=True,
    ),
    ProviderSpec(
        name="Grok (xAI)",
        base_url="https://api.x.ai/v1",
        default_model="grok-4",
        supports_reasoning_effort=False,
    ),
    ProviderSpec(
        name="Moonshot AI (Kimi)",
        base_url="https://api.moonshot.ai/v1",
        default_model="kimi-k3.1-pro",
        supports_reasoning_effort=False,
    ),
    ProviderSpec(
        name="Alibaba Cloud (Qwen)",
        base_url="https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1",
        default_model="qwen3.8-flash",
        supports_reasoning_effort=False,
    ),
)

PROVIDER_BY_NAME: Dict[str, ProviderSpec] = {p.name: p for p in PROVIDERS}
PROVIDER_NAMES: Tuple[str, ...] = tuple(p.name for p in PROVIDERS)


def get_provider(name: str) -> ProviderSpec:
    return PROVIDER_BY_NAME.get(name, PROVIDERS[0])


@dataclass(frozen=True)
class STTProviderSpec:
    name: str
    base_url: str
    default_model: str


STT_PROVIDERS: Tuple[STTProviderSpec, ...] = (
    STTProviderSpec(
        name="Groq",
        base_url="https://api.groq.com/openai/v1",
        default_model="whisper-large-v3-turbo",
    ),
    STTProviderSpec(
        name="OpenAI",
        base_url="https://api.openai.com/v1",
        default_model="whisper-1",
    ),
    STTProviderSpec(
        name="Deepgram",
        base_url="https://api.deepgram.com/v1/listen",
        default_model="nova-3",
    ),
)

STT_PROVIDER_BY_NAME: Dict[str, STTProviderSpec] = {p.name: p for p in STT_PROVIDERS}
STT_PROVIDER_NAMES: Tuple[str, ...] = tuple(p.name for p in STT_PROVIDERS)


def get_stt_provider(name: str) -> STTProviderSpec:
    return STT_PROVIDER_BY_NAME.get(name, STT_PROVIDERS[0])


def provider_supports_reasoning_effort(base_url: str, model: str) -> bool:
    """Return True only when the target OpenAI-compatible provider/model accepts `reasoning_effort`."""
    low_url = (base_url or "").strip().lower()
    low_model = (model or "").strip().lower()
    if "groq.com" in low_url or "script.google.com" in low_url:
        return "gpt-oss" in low_model or "qwen" in low_model
    if "api.openai.com" in low_url:
        return any(low_model.startswith(prefix) for prefix in ("o1", "o3", "o4", "gpt-5", "gpt-6"))
    return False


def model_supports_temperature(base_url: str, model: str) -> bool:
    """Return False for reasoning models that reject explicit `temperature` (HTTP 400)."""
    low_url = (base_url or "").strip().lower()
    low_model = (model or "").strip().lower()
    if "api.openai.com" in low_url:
        if any(low_model.startswith(prefix) for prefix in ("o1", "o3", "o4", "gpt-5", "gpt-6")):
            return False
    if "deepseek-reasoner" in low_model:
        return False
    if "moonshot" in low_url and any(tok in low_model for tok in ("kimi-k2.5", "kimi-k3", "thinking")):
        return False
    return True


def detect_provider_name(base_url: str) -> str:
    """Best-effort display name inferred from an OpenAI-compatible base URL."""
    low = (base_url or "").strip().lower().rstrip("/")
    for spec in PROVIDERS:
        if spec.base_url.lower().rstrip("/") == low:
            return spec.name
    if "openrouter.ai" in low:
        return "OpenRouter"
    return "Custom Provider" if low else "Groq"


def get_active_ai_context(base_llm_config: Any) -> Dict[str, Any]:
    """Return full resolved AI mode + provider + credential status (Keyring > .env).

    Reads secrets strictly from OS Keyring (never plaintext SQLite/JSON).
    """
    from secrets_store import (
        KEYRING_SENTINEL,
        get_provider_api_key,
        migrate_plaintext_keys_to_keyring,
    )

    ai_mode = "subscription"
    plan = "free_plan"
    local_installed = False
    selected_provider = ""
    saved_model = ""
    saved_base_url = ""
    db_key_marker = ""

    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()

        # Opportunistically migrate any legacy plaintext key into OS Keyring
        migrate_plaintext_keys_to_keyring()

        ai_mode = (UserPreferenceManager.get_value("ai_mode", "subscription") or "subscription").strip().lower()
        if ai_mode not in ("provider", "subscription", "local"):
            ai_mode = "subscription"
        plan = (UserPreferenceManager.get_value("plan", "free_plan") or "free_plan").strip()
        local_installed = (
            (UserPreferenceManager.get_value("local_models_installed", "false") or "false").strip().lower()
            == "true"
        )
        selected_provider = (UserPreferenceManager.get_value("selected_provider", "") or "").strip()
        saved_model = (UserPreferenceManager.get_value("llm_model", "") or "").strip()
        saved_base_url = (UserPreferenceManager.get_value("llm_base_url", "") or "").strip()
        db_key_marker = (UserPreferenceManager.get_value("llm_api_key", "") or "").strip()
    except Exception:
        pass

    # Handle Local Ollama mode first when user selected `ai_mode == "local"`
    if ai_mode == "local":
        try:
            from local_models import get_local_llm_status
            from agent.Ollama_model_detection import OllamaManager

            lstat = get_local_llm_status()
            if lstat["can_use_local"]:
                if not lstat["ollama_running"]:
                    OllamaManager(base_url=lstat["ollama_url"]).start_server(wait_sec=10)
                active_local = lstat["active_model"]
                ollama_v1 = f"{lstat['ollama_url'].rstrip('/')}/v1"
                local_timeout = max(float(getattr(base_llm_config, "timeout", 20.0) or 20.0), 180.0)
                # Thinking-only local models (e.g. `qwen3:*`) need room to finish `</think>` before
                # outputting their reply/tool call; non-thinking models stay capped at 512 for speed.
                if "qwen3" in (active_local or "").lower():
                    local_max_tokens = max(int(getattr(base_llm_config, "max_tokens", 2048) or 2048), 2048)
                else:
                    local_max_tokens = min(int(getattr(base_llm_config, "max_tokens", 1200) or 1200), 512)
                local_cfg = replace(
                    base_llm_config,
                    base_url=ollama_v1,
                    model=active_local,
                    api_key="ollama",
                    timeout=local_timeout,
                    max_tokens=local_max_tokens,
                    reasoning_effort=None,
                )
                return {
                    "ai_mode": "local",
                    "plan": plan,
                    "local_models_installed": True,
                    "ollama_installed": True,
                    "provider_name": "Ollama (Local)",
                    "model": active_local,
                    "base_url": ollama_v1,
                    "has_api_key": True,
                    "source": "ollama",
                    "llm_config": local_cfg,
                }
            return {
                "ai_mode": "local",
                "plan": plan,
                "local_models_installed": False,
                "ollama_installed": lstat["ollama_installed"],
                "provider_name": "Ollama (Local)",
                "model": lstat.get("active_model") or "",
                "base_url": f"{lstat['ollama_url'].rstrip('/')}/v1",
                "has_api_key": False,
                "source": "none",
                "llm_config": base_llm_config,
            }
        except Exception:
            pass

    # Handle GENO Membership / Subscription mode (`ai_mode == "subscription"`) -> GAS `action: "chat"`
    if ai_mode == "subscription":
        try:
            from backend_client import get_backend_url
            from secrets_store import get_auth_token

            backend_url = (get_backend_url() or "").strip()
            auth_tok = (get_auth_token() or "").strip()
            plan_display = "GENO Echo" if plan == "echo_plan" else "GENO Free"
            sub_model = (
                saved_model
                or (getattr(base_llm_config, "model", "") or "").strip()
                or PROVIDERS[0].default_model
            )
            if backend_url and auth_tok:
                sub_reasoning = (
                    getattr(base_llm_config, "reasoning_effort", "low") or "low"
                    if provider_supports_reasoning_effort(backend_url, sub_model)
                    else None
                )
                sub_max_tokens = max(
                    int(getattr(base_llm_config, "max_tokens", 1200) or 1200),
                    2048 if "gpt-oss" in sub_model.lower() else 1200,
                )
                sub_cfg = replace(
                    base_llm_config,
                    base_url=backend_url,
                    model=sub_model,
                    api_key=auth_tok,
                    timeout=max(float(getattr(base_llm_config, "timeout", 45.0) or 45.0), 45.0),
                    max_tokens=sub_max_tokens,
                    reasoning_effort=sub_reasoning,
                )
                return {
                    "ai_mode": "subscription",
                    "plan": plan,
                    "local_models_installed": local_installed,
                    "provider_name": plan_display,
                    "model": sub_model,
                    "base_url": backend_url,
                    "has_api_key": True,
                    "source": "subscription",
                    "llm_config": sub_cfg,
                }
            return {
                "ai_mode": "subscription",
                "plan": plan,
                "local_models_installed": local_installed,
                "provider_name": plan_display,
                "model": sub_model,
                "base_url": backend_url,
                "has_api_key": False,
                "source": "none",
                "llm_config": base_llm_config,
            }
        except Exception:
            pass

    # Look up API key in OS Keyring when active override marker is set
    keyring_key = ""
    if db_key_marker == KEYRING_SENTINEL and selected_provider:
        keyring_key = get_provider_api_key(selected_provider)
    elif db_key_marker and db_key_marker != KEYRING_SENTINEL:
        # Legacy fallback only if OS Keyring daemon wasn't reachable for migration
        keyring_key = db_key_marker

    env_key = (getattr(base_llm_config, "api_key", "") or "").strip()
    env_base_url = (getattr(base_llm_config, "base_url", "") or "").strip()
    env_model = (getattr(base_llm_config, "model", "") or "").strip()

    if keyring_key and selected_provider in PROVIDER_BY_NAME:
        spec = PROVIDER_BY_NAME[selected_provider]
        # Always use the canonical provider base_url from PROVIDER_BY_NAME so stale/malformed
        # SQLite URLs (e.g. `https://api.groq.com` missing `/openai/v1`) never cause 404 errors.
        effective_base_url = spec.base_url
        effective_model = saved_model or spec.default_model

        eff_reasoning = (
            getattr(base_llm_config, "reasoning_effort", "low")
            if provider_supports_reasoning_effort(effective_base_url, effective_model)
            else None
        )

        effective_cfg = replace(
            base_llm_config,
            base_url=effective_base_url,
            model=effective_model,
            api_key=keyring_key,
            reasoning_effort=eff_reasoning,
        )
        return {
            "ai_mode": ai_mode,
            "plan": plan,
            "local_models_installed": local_installed,
            "provider_name": selected_provider,
            "model": effective_model,
            "base_url": effective_base_url,
            "has_api_key": True,
            "source": "keyring",
            "llm_config": effective_cfg,
        }

    # No active Keyring override -> honor .env / .env.example if present
    # Normalize common base_url omission (e.g. `https://api.groq.com` -> `/openai/v1`)
    if env_base_url.rstrip("/").lower() == "https://api.groq.com":
        env_base_url = "https://api.groq.com/openai/v1"
    eff_reasoning = (
        getattr(base_llm_config, "reasoning_effort", "low")
        if provider_supports_reasoning_effort(env_base_url, env_model)
        else None
    )
    env_cfg = replace(base_llm_config, base_url=env_base_url, reasoning_effort=eff_reasoning)
    if env_key:
        pname = detect_provider_name(env_base_url)
        return {
            "ai_mode": ai_mode,
            "plan": plan,
            "local_models_installed": local_installed,
            "provider_name": pname,
            "model": env_model,
            "base_url": env_base_url,
            "has_api_key": True,
            "source": "env",
            "llm_config": env_cfg,
        }

    # Neither Keyring nor .env has an API key configured
    chosen_name = selected_provider if selected_provider in PROVIDER_BY_NAME else detect_provider_name(env_base_url)
    chosen_spec = PROVIDER_BY_NAME.get(chosen_name)
    chosen_model = saved_model or (chosen_spec.default_model if chosen_spec else env_model)
    return {
        "ai_mode": ai_mode,
        "plan": plan,
        "local_models_installed": local_installed,
        "provider_name": chosen_name,
        "model": chosen_model,
        "base_url": saved_base_url or (chosen_spec.base_url if chosen_spec else env_base_url),
        "has_api_key": False,
        "source": "none",
        "llm_config": env_cfg,
    }


def resolve_llm_config_from_preferences(base_llm_config: Any) -> Tuple[Any, str]:
    """Overlay active provider settings (Keyring + SQLite preferences) onto `LLMConfig`.

    Precedence:
    1. Active provider saved in OS Keyring (via GUI Settings or `geno config provider`).
    2. Otherwise `.env` / `.env.example` / environment variables untouched.

    Returns `(effective_llm_config, provider_display_name)`.
    """
    try:
        ctx = get_active_ai_context(base_llm_config)
        return ctx["llm_config"], ctx["provider_name"]
    except Exception:
        return base_llm_config, detect_provider_name(getattr(base_llm_config, "base_url", ""))


def diagnose_llm_preflight(base_llm_config: Any, *, language: str = "ar") -> Optional[Tuple[str, str]]:
    """Pre-flight check before calling the LLM; returns `(error_code, user_message)` or `None`.

    Tailors the spoken + displayed message based on the user's chosen `ai_mode`
    (`provider`, `subscription`, or `local`).
    """
    ctx = get_active_ai_context(base_llm_config)
    mode = ctx["ai_mode"]
    is_ar = (language or "ar").lower().startswith("ar")

    if mode == "local":
        if not ctx.get("ollama_installed", False):
            if is_ar:
                return (
                    "ollama_not_installed",
                    "برنامج Ollama غير مثبت على الجهاز. افتح الإعدادات ثم Local Models لتحميل Ollama والموديل المناسب لجهازك.",
                )
            return (
                "ollama_not_installed",
                "Ollama is not installed on this device. Open Settings, then Local Models to install Ollama and download a model.",
            )
        if not ctx["local_models_installed"]:
            if is_ar:
                return (
                    "local_not_installed",
                    "لا يوجد موديل محلي محمّل في Ollama حالياً. افتح الإعدادات ثم Local Models لتحميل أنسب موديل لجهازك، أو حوّل إلى AI Providers.",
                )
            return (
                "local_not_installed",
                "No local LLM model is downloaded in Ollama yet. Open Settings, then Local Models to download one, or switch to AI Providers.",
            )
        if not ctx["has_api_key"]:
            if is_ar:
                return (
                    "local_not_running",
                    "الوضع المحلي مفعل ولكن خدمة Ollama غير متصلة حالياً. شغّل Ollama أو حوّل إلى AI Providers.",
                )
            return (
                "local_not_running",
                "Local mode is active, but the Ollama service is not responding right now. Start Ollama or switch to AI Providers.",
            )
        return None

    if mode == "subscription":
        if not ctx["has_api_key"]:
            plan_name = "GENO Echo" if ctx["plan"] == "echo_plan" else "GENO Free"
            if is_ar:
                return (
                    "subscription_unconfigured",
                    f"أنت تستخدم وضع الاشتراك {plan_name}، لكن الحساب غير مسجل أو الاشتراك غير مفعل. سجّل الدخول من الإعدادات ثم Membership أو أضف API Key في AI Providers.",
                )
            return (
                "subscription_unconfigured",
                f"You are using the {plan_name} subscription mode, but no active subscription session is configured. Sign in under Settings Membership, or add an API key in AI Providers.",
            )
        return None

    # Default mode: "provider"
    if not ctx["has_api_key"]:
        prov = ctx["provider_name"]
        if is_ar:
            return (
                "missing_api_key",
                f"لم يتم إضافة API Key لمزود {prov}. افتح الإعدادات ثم AI Providers وأضف المفتاح الخاص بك.",
            )
        return (
            "missing_api_key",
            f"No API key is configured for {prov}. Open Settings, go to AI Providers, and save your API key.",
        )

    return None


def classify_llm_error(exc: Exception, base_llm_config: Any, *, language: str = "ar") -> Tuple[str, str]:
    """Turn an LLM/network/auth exception into a clear mode-aware `(error_code, user_message)`."""
    ctx = get_active_ai_context(base_llm_config)
    mode = ctx["ai_mode"]
    prov = ctx["provider_name"]
    model = ctx["model"]
    plan_name = "GENO Echo" if ctx["plan"] == "echo_plan" else "GENO Free"
    is_ar = (language or "ar").lower().startswith("ar")

    raw = f"{type(exc).__name__}: {exc}".lower()

    is_auth = any(
        tok in raw
        for tok in (
            "401",
            "403",
            "authenticationerror",
            "permissiondeniederror",
            "invalid api key",
            "invalid_api_key",
            "incorrect api key",
            "unauthorized",
            "api key not valid",
            "invalid x-api-key",
            "not-configured",
        )
    )
    is_bad_url = "unknown request url" in raw
    is_model = (not is_bad_url) and any(
        tok in raw
        for tok in (
            "404",
            "notfounderror",
            "model_not_found",
            "model not found",
            "does not exist",
            "decommissioned",
            "invalid model",
        )
    )
    is_quota = any(
        tok in raw
        for tok in (
            "402",
            "429",
            "daily_limit_reached",
            "daily limit",
            "ratelimiterror",
            "insufficient_quota",
            "insufficient balance",
            "payment required",
            "suspended",
            "balance",
            "quota",
            "billing",
            "credit",
        )
    )
    is_timeout = any(
        tok in raw
        for tok in (
            "timeouterror",
            "timed out",
            "timeout",
        )
    )
    is_conn = (not is_timeout) and any(
        tok in raw
        for tok in (
            "apiconnectionerror",
            "connection error",
            "connecterror",
            "connection refused",
            "name or service not known",
            "failed to establish",
        )
    )

    if mode == "local":
        if is_timeout:
            if is_ar:
                return (
                    "local_timeout",
                    f"الموديل المحلي {model} استغرق وقتاً طويلاً للرد على المعالج. جرب تاني أو نزّل موديل أخف من Local Models.",
                )
            return (
                "local_timeout",
                f"Local model {model} timed out on CPU. Try again or download a lighter model in Local Models.",
            )
        if is_conn or is_auth:
            if is_ar:
                return (
                    "local_unreachable",
                    f"تعذر الاتصال بالموديل المحلي {model}. تأكد إن الموديل المحلي شغال في Settings ثم Local Models.",
                )
            return (
                "local_unreachable",
                f"Could not connect to your local model {model}. Make sure your local model service is running.",
            )
        if is_model:
            if is_ar:
                return (
                    "local_model_missing",
                    f"الموديل المحلي {model} غير موجود. تأكد من اسمه وتثبيته من Settings ثم Local Models.",
                )
            return (
                "local_model_missing",
                f"The local model {model} was not found. Check its name in Settings under Local Models.",
            )

    if mode == "subscription":
        if is_auth:
            if is_ar:
                return (
                    "subscription_auth_error",
                    f"فشل التحقق من اشتراك {plan_name}. أعد تسجيل الدخول أو راجع حالتك في Settings ثم Membership.",
                )
            return (
                "subscription_auth_error",
                f"Authentication failed for your {plan_name} subscription. Please sign in again under Settings Membership.",
            )
        if is_quota:
            if is_ar:
                return (
                    "subscription_quota",
                    f"تم الوصول للحد الأقصى لاشتراك {plan_name}. يمكنك الترقية من Settings ثم Membership أو استخدام AI Provider.",
                )
            return (
                "subscription_quota",
                f"Your {plan_name} subscription limit was reached. Upgrade in Settings Membership or switch to an AI Provider.",
            )

    # Provider mode (and general fallback)
    if is_auth:
        if is_ar:
            return (
                "invalid_api_key",
                f"الـ API Key بتاع {prov} غير صحيح أو منتهي الصلاحية. راجعه في الإعدادات ثم AI Providers.",
            )
        return (
            "invalid_api_key",
            f"The API key for {prov} is invalid or expired. Please check it in Settings under AI Providers.",
        )

    if is_model:
        if is_ar:
            return (
                "invalid_model",
                f"اسم الموديل {model} غير صحيح أو غير متاح على {prov}. راجع اسم الموديل في الإعدادات ثم AI Providers.",
            )
        return (
            "invalid_model",
            f"The model {model} is invalid or unavailable on {prov}. Check the Model Name in Settings under AI Providers.",
        )

    if is_quota:
        if is_ar:
            return (
                "quota_exceeded",
                f"الرصيد أو الحد المتاح على {prov} انتهى مؤقتاً. راجع حسابك في {prov} أو جرب مزود آخر.",
            )
        return (
            "quota_exceeded",
            f"Rate limit or quota reached on {prov}. Check your account quota or try another provider.",
        )

    if is_conn or is_timeout:
        if is_ar:
            return (
                "connection_error",
                f"تعذر الاتصال بخدمة {prov}. تأكد من اتصالك بالإنترنت وحاول تاني.",
            )
        return (
            "connection_error",
            f"Could not connect to {prov}. Check your internet connection and try again.",
        )

    if is_ar:
        return (
            "llm_error",
            f"حدث خطأ أثناء الاتصال بمزود {prov} ({model}). راجع الإعدادات أو السجل لمعرفة التفاصيل.",
        )
    return (
        "llm_error",
        f"An error occurred while contacting {prov} ({model}). Check Settings or Logs for details.",
    )
