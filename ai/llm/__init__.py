"""LLM client for any OpenAI-compatible chat-completions endpoint."""

import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

import requests

from backend import config


class LLMError(RuntimeError):
    """Provider error with a machine-readable ``kind``.

    kind is one of: config | auth | quota | daily_quota_exhausted |
    rate_limit | not_found | unavailable | timeout | invalid | unknown.
    """

    def __init__(self, message, kind="unknown", status_code=None):
        super().__init__(message)
        self.kind = kind
        self.status_code = status_code


LLM_STATUS_MESSAGES = {
    "available": "Language model connected.",
    "not_configured": "No language model is configured.",
    "authentication_failed": (
        "Language model authentication failed. Check the configured API key in Settings."
    ),
    "rate_limited": (
        "Language model rate limit reached temporarily; using context-aware offline support."
    ),
    "daily_quota_exhausted": (
        "Language model daily quota is exhausted; using context-aware offline support."
    ),
    "provider_outage": (
        "Language model provider is temporarily unavailable; using context-aware offline support."
    ),
    "unavailable": (
        "Language model is currently unavailable; using context-aware offline support."
    ),
    "bypassed": "Language model bypassed for crisis safety protocol.",
}


def status_from_error(exc):
    """Map an LLMError (or its kind) to a user-safe backend LLM status."""
    kind = getattr(exc, "kind", exc) if exc is not None else "unknown"
    if kind == "config":
        return "not_configured"
    if kind == "auth":
        return "authentication_failed"
    if kind in ("daily_quota_exhausted", "quota"):
        return "daily_quota_exhausted"
    if kind == "rate_limit":
        return "rate_limited"
    if kind in ("unavailable", "timeout", "not_found", "invalid", "unknown"):
        return "provider_outage"
    return "provider_outage"


def safe_status_message(status, language="en"):
    """Return a clean user-facing status note with no secrets or raw errors."""
    if language == "ar":
        ar_map = {
            "available": "الموديل اللغوي متصل ويعمل.",
            "not_configured": "لم يتم إعداد موديل لغوي؛ يتم استخدام الردود الاحتياطية الواعية بالسياق.",
            "authentication_failed": "تعذر التحقق من مفتاح الموديل اللغوي؛ يتم استخدام الردود الاحتياطية الواعية بالسياق.",
            "rate_limited": "تم الوصول مؤقتاً لحد الطلبات للموديل اللغوي؛ يتم استخدام الردود الاحتياطية الواعية بالسياق.",
            "daily_quota_exhausted": "تم استنفاد الحصة اليومية للموديل اللغوي؛ يتم استخدام الردود الاحتياطية الواعية بالسياق.",
            "provider_outage": "مزود الموديل اللغوي غير متاح مؤقتاً؛ يتم استخدام الردود الاحتياطية الواعية بالسياق.",
            "unavailable": "الموديل اللغوي غير متاح حالياً؛ يتم استخدام الردود الاحتياطية الواعية بالسياق.",
            "bypassed": "تم تفعيل بروتوكول الأمان مباشرة بدون استخدام الموديل اللغوي.",
        }
        return ar_map.get(status, ar_map["unavailable"])
    return LLM_STATUS_MESSAGES.get(status, LLM_STATUS_MESSAGES["unavailable"])


def _is_daily_quota_429(response_text):
    low = (response_text or "").lower()
    return any(tok in low for tok in (
        "tpd",
        "tokens per day",
        "per day",
        "daily",
        "insufficient_quota",
        "exceeded your current quota",
        "quota exhausted",
        "daily limit",
    ))


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    latency_s: float
    usage: dict = field(default_factory=dict)


class OpenAICompatibleClient:
    name = "openai-compatible"

    def __init__(self, base_url=None, api_key=None, model=None, timeout=None):
        self.base_url = (base_url or config.LLM_BASE_URL).rstrip("/")
        self.api_key = config.LLM_API_KEY if api_key is None else api_key
        self.model = model or config.LLM_MODEL
        self.timeout = timeout or config.LLM_TIMEOUT
        if not self.base_url:
            raise LLMError(
                "LLM base URL is not configured (SANO_LLM_BASE_URL).",
                kind="config",
            )

    def _effective_temperature(self, temperature):
        if temperature is not None:
            return temperature
        cfg_temp = getattr(config, "LLM_TEMPERATURE", 0.5)
        try:
            val = float(cfg_temp)
        except (TypeError, ValueError):
            val = 0.5
        # Avoid near-zero temperature that produces rigid repetitive phrasing.
        return max(val, 0.45)

    def chat(self, messages, max_tokens=None, temperature=None, retries=2):
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or config.LLM_MAX_TOKENS,
            "temperature": self._effective_temperature(temperature),
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        started = time.perf_counter()
        last_error = None
        for attempt in range(retries + 1):
            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                )
                if response.status_code in (401, 403):
                    raise LLMError(
                        "Authentication failed: the provider rejected the API key. "
                        "Check your key in Settings, or leave it empty for a local model.",
                        kind="auth",
                        status_code=response.status_code,
                    )
                if response.status_code == 402:
                    raise LLMError(
                        "402 Payment Required: this provider account has no inference "
                        "credits left. Top up or switch to another configured endpoint.",
                        kind="quota",
                        status_code=402,
                    )
                if response.status_code == 404:
                    raise LLMError(
                        f"Endpoint returned 404 for model {self.model!r}. Check that "
                        "the base URL ends with /v1 and the model name is valid.",
                        kind="not_found",
                        status_code=404,
                    )
                if response.status_code == 429:
                    if _is_daily_quota_429(response.text):
                        raise LLMError(
                            "HTTP 429: daily token quota exhausted for this model.",
                            kind="daily_quota_exhausted",
                            status_code=429,
                        )
                    last_error = LLMError(
                        "HTTP 429: rate limit reached temporarily.",
                        kind="rate_limit",
                        status_code=429,
                    )
                    if attempt < retries:
                        time.sleep(min(2 ** attempt, 8))
                    continue
                if response.status_code in (500, 502, 503, 504):
                    last_error = LLMError(
                        f"Provider temporary outage (HTTP {response.status_code}).",
                        kind="unavailable",
                        status_code=response.status_code,
                    )
                    if attempt < retries:
                        time.sleep(min(2 ** attempt, 8))
                    continue
                response.raise_for_status()
                data = response.json()
                text = data["choices"][0]["message"]["content"].strip()
                if not text:
                    raise LLMError(
                        "Provider returned an empty completion.", kind="invalid"
                    )
                return LLMResult(
                    text=text,
                    provider=self.name,
                    model=self.model,
                    latency_s=round(time.perf_counter() - started, 3),
                    usage=data.get("usage", {}),
                )
            except LLMError:
                raise
            except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
                if isinstance(exc, requests.Timeout):
                    last_error = LLMError("Provider request timed out.", kind="timeout")
                elif isinstance(exc, (KeyError, IndexError, ValueError)):
                    last_error = LLMError(
                        "Invalid provider response format.", kind="invalid"
                    )
                else:
                    last_error = LLMError(
                        f"Network error contacting provider: {type(exc).__name__}",
                        kind="unavailable",
                    )
                if attempt < retries:
                    time.sleep(min(2 ** attempt, 8))

        kind = getattr(last_error, "kind", "unknown")
        status_code = getattr(last_error, "status_code", None)
        raise LLMError(
            f"LLM request failed after {retries + 1} attempts: {last_error}",
            kind=kind,
            status_code=status_code,
        )

    def describe(self):
        host = urlparse(self.base_url).netloc or self.base_url
        return {
            "base_url": self.base_url,
            "host": host,
            "model": self.model,
            "key_set": bool(self.api_key),
        }


class LocalTransformersClient:
    """In-process Qwen-style generation (the notebook's approach). Optional."""

    name = "local-transformers"

    def __init__(self, model_id="Qwen/Qwen3-4B", load_in_4bit=True, max_new_tokens=400):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self._load(load_in_4bit)

    def _load(self, load_in_4bit):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        kwargs = {"device_map": "auto"}
        if load_in_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)

    def chat(self, messages, max_tokens=None, temperature=None, retries=0):
        started = time.perf_counter()
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_tokens or self.max_new_tokens,
            temperature=temperature if temperature is not None else max(float(getattr(config, "LLM_TEMPERATURE", 0.5) or 0.5), 0.45),
            top_p=0.8,
            top_k=20,
            repetition_penalty=1.15,
            do_sample=True,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        text = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
        return LLMResult(
            text=text,
            provider=self.name,
            model=self.model_id,
            latency_s=round(time.perf_counter() - started, 3),
        )


def _cooldown_seconds(exc):
    kind = getattr(exc, "kind", "unknown")
    if kind in ("daily_quota_exhausted", "quota"):
        now = time.time()
        midnight = now - (now % 86400) + 86400
        return max(60.0, midnight - now)
    if kind == "rate_limit":
        return 30.0
    if kind == "auth":
        return 3600.0
    if kind in ("not_found", "config"):
        return 21600.0
    return 60.0


class FailoverClient:
    """Try each configured endpoint in order, remembering which ones failed."""

    name = "failover"

    def __init__(self, endpoints, timeout=None):
        self.clients = [
            OpenAICompatibleClient(
                base_url=end["base_url"],
                api_key=end.get("api_key", ""),
                model=end.get("model"),
                timeout=timeout,
            )
            for end in endpoints
        ]
        if not self.clients:
            raise LLMError("No language model endpoint is configured.", kind="config")
        self.timeout = timeout or config.LLM_TIMEOUT
        self._cooldown = {}

    def chat(self, messages, max_tokens=None, temperature=None, retries=2):
        now = time.monotonic()
        errors = []
        for index, client in enumerate(self.clients):
            if self._cooldown.get(index, 0.0) > now:
                continue
            try:
                result = client.chat(
                    messages, max_tokens=max_tokens,
                    temperature=temperature, retries=retries,
                )
                self._cooldown.pop(index, None)
                return result
            except LLMError as exc:
                errors.append(exc)
                self._cooldown[index] = time.monotonic() + _cooldown_seconds(exc)
        if errors:
            raise errors[0]
        raise LLMError(
            "Every configured model is cooling down after a recent failure; "
            "try again shortly.",
            kind="rate_limit",
            status_code=429,
        )

    def describe(self):
        return {
            "endpoints": [client.describe() for client in self.clients],
            "model": self.clients[0].model,
        }


def build_client(kind="auto"):
    """Resolve a client from configuration, or None when nothing is set up."""
    if kind == "auto":
        endpoints = config.llm_endpoints()
        if len(endpoints) > 1:
            return FailoverClient(endpoints)
        if endpoints:
            return OpenAICompatibleClient()
        return None
    if kind == "openai-compatible":
        return OpenAICompatibleClient()
    if kind == "local":
        return LocalTransformersClient()
    if kind == "none":
        return None
    raise ValueError(f"Unknown client kind {kind!r}")