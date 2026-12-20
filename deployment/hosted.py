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
        from agents.agent_two import GeminiInteractionsClient, OpenAICompatibleClient

        if self.provider == "gemini":
            return GeminiInteractionsClient(api_key=self.key, model=self.model, timeout=timeout,
                                            thinking_level=self.thinking or None)
        return OpenAICompatibleClient(api_key=self.key, model=self.model, base_url=self.url, timeout=timeout)


def enabled(name: str, default: bool) -> bool:
    flag = os.getenv(name)
    return default if flag is None else flag.strip().lower() in ("1", "true", "yes", "on")


def hosted_models() -> tuple[HostedModel, ...]:
    provider = (os.getenv("LLM_PROVIDER") or settings.llm_provider or "auto").strip().lower()
    gemini = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
              or settings.gemini_api_key or "").strip()
    generic = (os.getenv("LLM_API_KEY") or "").strip()
    url = (os.getenv("LLM_API_URL") or settings.llm_api_url).strip().rstrip("/")
    host = urlparse(url).hostname
    model = (os.getenv("LLM_API_MODEL") or settings.llm_api_model).strip()
    google_model = model.lower().startswith(("gemini-", "gemma-", "models/"))
    # Older deployments stored Google's key in LLM_API_KEY. Never forward it
    # to an OpenAI-compatible endpoint when selecting a backup.
    if provider == "gemini" or (provider == "auto" and google_model):
        gemini = gemini or generic
        generic = ""
    chain = []
    if gemini and provider in ("auto", "gemini"):
        primary = (os.getenv("GEMINI_MODEL") or (model if google_model else settings.gemini_model)).strip()
        thinking = (os.getenv("GEMINI_THINKING_LEVEL") or settings.gemini_thinking_level or "").strip()
        chain.append(HostedModel("gemini", primary, gemini, thinking=thinking))
    # A named provider key belongs only to that provider. Custom endpoints
    # use the explicitly configured LLM_API_KEY.
    if host == "api.groq.com":
        generic = (os.getenv("GROQ_API_KEY") or generic).strip()
        if google_model:
            model = "qwen/qwen3.8-27b"
    elif host == "api.openai.com":
        generic = (os.getenv("OPENAI_API_KEY") or generic).strip()
    elif host in ("dashscope-intl.aliyuncs.com", "dashscope.aliyuncs.com"):
        generic = (os.getenv("QWEN_API_KEY") or generic).strip()
    if (generic and generic != gemini and (not google_model or host == "api.groq.com")
            and provider in ("auto", "openai_compatible", "groq", "qwen")):
        name = "groq" if host == "api.groq.com" else "openai_compatible"
        chain.append(HostedModel(name, model, generic, url))
    if chain and chain[0].provider == "gemini":
        backup = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-4-neon").strip()
        if backup and backup != chain[0].model:
            chain.append(HostedModel("gemini", backup, gemini, thinking=chain[0].thinking))
    return tuple(chain)


def request_timeout(count):
    try:
        seconds = float(os.getenv("LLM_API_TIMEOUT_S") or settings.llm_api_timeout_s)
    except ValueError:
        seconds = settings.llm_api_timeout_s
    # Leave room for failover and the phone's 20 second request deadline.
    return max(2.0, min(seconds, 12.0 / count))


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
