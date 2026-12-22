"""One ordered provider configuration for readiness checks and inference."""

import os
from dataclasses import dataclass, field
from functools import lru_cache
from urllib.parse import urlparse

from deployment.config import settings


@dataclass(frozen=True)
class HostedModel:
    provider: str
    model: str
    key: str = field(repr=False)
    url: str = ""
    thinking: str = ""

    def client(self, timeout):
        from agents.agent_two import (
            GeminiInteractionsClient,
            OpenAICompatibleClient,
            SubQClient,
        )

        if self.provider == "gemini":
            return GeminiInteractionsClient(api_key=self.key, model=self.model, timeout=timeout,
                                            thinking_level=self.thinking or None)
        if self.provider == "subq":
            return SubQClient(api_key=self.key, model=self.model, base_url=self.url,
                              timeout=timeout, reasoning_effort=self.thinking or "low")
        return OpenAICompatibleClient(api_key=self.key, model=self.model, base_url=self.url,
                                      timeout=timeout)


def enabled(name: str, default: bool) -> bool:
    flag = os.getenv(name)
    return default if flag is None else flag.strip().lower() in ("1", "true", "yes", "on")


def hosted_models() -> tuple[HostedModel, ...]:
    """Build ordered hosted LLM failover chain.

    Default ``auto`` order when keys are configured:
      1. Google Gemini (default ``gemini-4-hydrogen``)
      2. Subquadratic Savant (default ``subq-savant-1.4`` via ``SUBQ_API_KEY``)
      3. OpenAI-compatible / Groq backup (``GROQ_API_KEY`` or ``LLM_API_KEY``)
      4. Optional explicit ``GEMINI_FALLBACK_MODEL`` (skipped when unset/empty)
    """
    provider = (os.getenv("LLM_PROVIDER") or settings.llm_provider or "auto").strip().lower()
    gemini = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
              or settings.gemini_api_key or "").strip()
    subq_key = (os.getenv("SUBQ_API_KEY") or settings.subq_api_key or "").strip()
    subq_url = (os.getenv("SUBQ_API_URL") or settings.subq_api_url or "https://api.subq.ai/v1").strip().rstrip("/")
    subq_model = (os.getenv("SUBQ_MODEL") or settings.subq_model or "subq-savant-1.4").strip()
    subq_effort = (os.getenv("SUBQ_REASONING_EFFORT") or settings.subq_reasoning_effort or "low").strip().lower()

    generic = (os.getenv("LLM_API_KEY") or "").strip()
    url = (os.getenv("LLM_API_URL") or settings.llm_api_url).strip().rstrip("/")
    host = urlparse(url).hostname or ""
    model = (os.getenv("LLM_API_MODEL") or settings.llm_api_model).strip()
    google_model = model.lower().startswith(("gemini-", "gemma-", "models/"))

    # Older deployments stored Google's key in LLM_API_KEY. Never forward it
    # to an OpenAI-compatible endpoint when selecting a backup.
    if provider == "gemini" or (provider == "auto" and google_model):
        gemini = gemini or generic
        generic = ""

    chain = []

    # 1. Primary: Google Gemini (gemini-4-hydrogen)
    if gemini and provider in ("auto", "gemini"):
        primary = (os.getenv("GEMINI_MODEL") or (model if google_model else settings.gemini_model)).strip()
        thinking = (os.getenv("GEMINI_THINKING_LEVEL") or settings.gemini_thinking_level or "").strip()
        chain.append(HostedModel("gemini", primary, gemini, thinking=thinking))

    # 2. Primary fallback: Subquadratic Savant 1.4 (SUBQ_API_KEY)
    if subq_key and provider in ("auto", "subq"):
        chain.append(HostedModel("subq", subq_model, subq_key, url=subq_url, thinking=subq_effort))

    # 3. Secondary OpenAI-compatible / Groq / Qwen / custom SubQ endpoint
    if host == "api.groq.com":
        generic = (os.getenv("GROQ_API_KEY") or generic).strip()
        if google_model:
            model = "qwen/qwen3.8-27b"
    elif host.endswith("subq.ai"):
        generic = (subq_key or generic).strip()
        if google_model:
            model = subq_model
    elif host == "api.openai.com":
        generic = (os.getenv("OPENAI_API_KEY") or generic).strip()
    elif host in ("dashscope-intl.aliyuncs.com", "dashscope.aliyuncs.com"):
        generic = (os.getenv("QWEN_API_KEY") or generic).strip()

    already_added_subq = any(item.provider == "subq" for item in chain)
    if (generic and generic != gemini
            and not (host.endswith("subq.ai") and already_added_subq)
            and (not google_model or host in ("api.groq.com",) or host.endswith("subq.ai"))):
        if host.endswith("subq.ai") and provider in ("auto", "subq", "openai_compatible"):
            chain.append(HostedModel("subq", model, generic, url=url, thinking=subq_effort))
        elif not host.endswith("subq.ai") and provider in ("auto", "openai_compatible", "groq", "qwen"):
            name = "groq" if host == "api.groq.com" else "openai_compatible"
            chain.append(HostedModel(name, model, generic, url))

    # 4. Optional explicit secondary Gemini model ONLY when explicitly requested.
    # Never auto-append gemini-4-neon unless GEMINI_FALLBACK_MODEL is set.
    if chain and chain[0].provider == "gemini":
        backup = os.getenv("GEMINI_FALLBACK_MODEL", "").strip()
        if backup and backup != chain[0].model:
            chain.append(HostedModel("gemini", backup, gemini, thinking=chain[0].thinking))

    return tuple(chain)


def request_timeout(count):
    try:
        seconds = float(os.getenv("LLM_API_TIMEOUT_S") or settings.llm_api_timeout_s)
    except ValueError:
        seconds = settings.llm_api_timeout_s
    # Give each provider enough headroom for reasoning models (Gemini 4 Hydrogen /
    # SubQ Savant 1.4) instead of starving them at 4s when multiple backups exist.
    n = max(1, int(count))
    per_hop_cap = 15.0 if n <= 2 else max(8.0, 26.0 / n)
    return max(5.0, min(seconds, per_hop_cap))


@lru_cache(maxsize=4)
def _clients(chain, timeout):
    from agents.agent_two import FallbackLLMClient

    clients = [entry.client(timeout) for entry in chain]
    return FallbackLLMClient(clients) if len(clients) > 1 else clients[0]


def api_client():
    """Share provider selection and transient error cooldown across callers."""
    if not enabled("LLM_API_ENABLED", settings.llm_api_enabled):
        return None
    chain = hosted_models()
    return _clients(chain, request_timeout(len(chain))) if chain else None
