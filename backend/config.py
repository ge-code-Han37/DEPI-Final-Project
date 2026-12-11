"""Configuration for the SANO assistant, RAG store and ML service.

Every value can be overridden with an environment variable so the same code
runs locally, in CI and in a deployment without edits.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path=None):
    """Load KEY=VALUE lines from a .env file into os.environ.

    The real environment always wins, so a shell/Settings value is never
    silently replaced by the file. The file itself is git-ignored: it is where
    the API key lives, out of source code, logs and the browser.
    """
    path = Path(path or PROJECT_ROOT / ".env")
    loaded = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return loaded
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.lower().startswith("export "):
            line = line[7:].lstrip()
        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        loaded[key] = value
        os.environ.setdefault(key, value)
    return loaded


ENV_FILE = Path(os.environ.get("SANO_ENV_FILE", PROJECT_ROOT / ".env"))
load_dotenv = _load_dotenv(ENV_FILE)

# --- knowledge base --------------------------------------------------------
RESOURCES_DIR = Path(os.environ.get("SANO_RESOURCES_DIR", PROJECT_ROOT / "ai" / "resources"))
KB_DIR = Path(os.environ.get("SANO_KB_DIR", PROJECT_ROOT / "ai" / "data" / "kb"))
CHUNKS_PATH = KB_DIR / "chunks.jsonl"
INDEX_PATH = KB_DIR / "index.joblib"
MANIFEST_PATH = KB_DIR / "manifest.json"

CHUNK_CHARS = int(os.environ.get("SANO_CHUNK_CHARS", 1100))
CHUNK_OVERLAP_CHARS = int(os.environ.get("SANO_CHUNK_OVERLAP", 180))
MIN_CHUNK_CHARS = 200
TOP_K = int(os.environ.get("SANO_TOP_K", 5))
# Minimum cosine similarity for a chunk to be usable as evidence. Chunks that
# match no query topic are rejected before this threshold is applied.
MIN_RELEVANCE = float(os.environ.get("SANO_MIN_RELEVANCE", 0.02))

# "tfidf" (default, no heavy dependencies) or "minilm" (sentence-transformers
# + FAISS, matching the original Colab prototype; needs torch installed).
RETRIEVER_BACKEND = os.environ.get("SANO_RETRIEVER", "tfidf")
MINILM_MODEL = os.environ.get(
    "SANO_MINILM_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# --- ML service ------------------------------------------------------------
ML_OUTPUT_DIR = Path(os.environ.get("SANO_ML_DIR", PROJECT_ROOT / "ai" / "modeling" / "outputs"))
ML_VARIANT = os.environ.get("SANO_ML_VARIANT", "adults")
ML_PREFERRED_MODEL = os.environ.get("SANO_ML_MODEL", "hgb")   # hgb | lr
ML_WEIGHTING = os.environ.get("SANO_ML_WEIGHTING", "balanced")

# --- LLM -------------------------------------------------------------------
# Any OpenAI-compatible chat endpoint works (Freebuff API, Ollama /v1, vLLM,
# OpenAI). With no key configured the assistant falls back to a deterministic
# extractive generator so the pipeline is testable offline.
LLM_BASE_URL = os.environ.get("SANO_LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.environ.get("SANO_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
LLM_MODEL = os.environ.get("SANO_LLM_MODEL", "gpt-4o-mini")
LLM_TIMEOUT = float(os.environ.get("SANO_LLM_TIMEOUT", 60))
LLM_MAX_TOKENS = int(os.environ.get("SANO_LLM_MAX_TOKENS", 700))
LLM_TEMPERATURE = float(os.environ.get("SANO_LLM_TEMPERATURE", 0.3))
# Same provider and key, other models. A provider quota is usually per model,
# so a model whose daily tokens are used up can hand over to another one
# instead of dropping the conversation into scripted replies.
LLM_MODEL_FALLBACKS = [
    m.strip() for m in os.environ.get("SANO_LLM_MODEL_FALLBACKS", "").split(",")
    if m.strip()
]


def llm_endpoints():
    """Every configured endpoint, primary first.

    SANO_LLM_MODEL_FALLBACKS adds other models on the same provider/key, and
    SANO_LLM_FALLBACK_<n>_BASE_URL / _API_KEY / _MODEL add a different
    provider, so one exhausted quota or a provider outage does not stop the
    conversation. Duplicates are dropped.
    """
    endpoints = []
    seen = set()

    def add(base_url, api_key, model):
        base_url = (base_url or "").rstrip("/")
        if not base_url:
            return
        model = (model or LLM_MODEL or "").strip()
        signature = (base_url, model, api_key or "")
        if signature in seen:
            return
        seen.add(signature)
        endpoints.append({
            "base_url": base_url,
            "api_key": api_key if api_key is not None else LLM_API_KEY,
            "model": model,
        })

    if LLM_BASE_URL:
        add(LLM_BASE_URL, LLM_API_KEY, LLM_MODEL)
        for model in LLM_MODEL_FALLBACKS:
            add(LLM_BASE_URL, LLM_API_KEY, model)

    for index in range(1, 6):
        base = os.environ.get(f"SANO_LLM_FALLBACK_{index}_BASE_URL")
        if not base:
            continue
        add(
            base,
            os.environ.get(f"SANO_LLM_FALLBACK_{index}_API_KEY", ""),
            os.environ.get(f"SANO_LLM_FALLBACK_{index}_MODEL") or LLM_MODEL,
        )
    return endpoints

# --- product framing -------------------------------------------------------
DISCLAIMER_EN = (
    "This is a self-report severity estimate and general information, "
    "not a clinical diagnosis."
)
DISCLAIMER_AR = (
    "هذا تقدير شدة مبني على استبيان ذاتي ومعلومات عامة، وليس تشخيصاً طبياً."
)


def llm_configured():
    """True when a chat endpoint is set, with or without an API key.

    Ollama, LM Studio and vLLM need no key; a public provider with a missing or
    wrong key answers HTTP 401, which `sano.llm` reports with a clear message
    instead of pretending the model is offline.
    """
    return bool(LLM_BASE_URL)
