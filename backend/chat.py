"""Local chat UI for the SANO assistant.

    python -m sano.chat                 # opens http://127.0.0.1:8765
    python -m sano.chat --port 9000 --no-browser

Standard library only. The page lets you paste the base URL / key / model of
any OpenAI-compatible endpoint (Groq, Google AI Studio, OpenRouter, Ollama,
LM Studio, vLLM, OpenAI...) and chat with the full pipeline: safety screen,
retrieval over the local knowledge base, grounded generation and citations.

With no endpoint configured it answers greetings, support and clarification
through scripted replies (composed per message, matched to the user's dialect)
and says plainly that generation is unavailable, so the UI is usable
immediately without a key.
"""

import argparse
import copy
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from . import config
from ai import llm
from ai.pipeline import SanoAssistant

EXAMPLE_ANSWERS = config.PROJECT_ROOT / "backend" / "examples" / "dass_answers_example.json"

_retriever = None
_retriever_lock = threading.Lock()
_sessions = {}
_sessions_lock = threading.Lock()


def shared_retriever():
    """Load the 9 MB retrieval index once and share it between sessions."""
    global _retriever
    with _retriever_lock:
        if _retriever is None:
            from ai.rag.retriever import Retriever
            _retriever = Retriever.load()
        return _retriever


def _clean_config(raw):
    raw = raw or {}
    base = str(raw.get("base_url") or "").strip().rstrip("/")
    return {
        "base_url": base,
        "api_key": str(raw.get("api_key") or "").strip(),
        "model": str(raw.get("model") or "").strip(),
        "temperature": raw.get("temperature"),
    }


def server_llm_config():
    """Endpoint from the environment / .env, or None when nothing is set."""
    if not config.llm_configured():
        return None
    return {
        "base_url": config.LLM_BASE_URL,
        "api_key": config.LLM_API_KEY,
        "model": config.LLM_MODEL,
        "temperature": None,
    }


def _host(url):
    return urlparse(url or "").netloc or url or ""


def make_assistant(cfg, history=None):
    history = list(history or [])
    if not cfg["base_url"]:
        return SanoAssistant(retriever=shared_retriever(), history=history)
    client = llm.OpenAICompatibleClient(
        base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        model=cfg["model"] or config.LLM_MODEL,
        timeout=120,
    )
    return SanoAssistant(retriever=shared_retriever(), client=client, history=history)


def get_session(sid, cfg):
    """Return (assistant, rebuilt). Rebuilds when the endpoint settings change."""
    signature = json.dumps(
        [cfg["base_url"], cfg["api_key"], cfg["model"]], sort_keys=True
    )
    with _sessions_lock:
        session = _sessions.get(sid)
        if session and session["signature"] == signature:
            return session["assistant"], False
        history = session["assistant"].history if session else []
        assistant = make_assistant(cfg, history)
        _sessions[sid] = {"assistant": assistant, "signature": signature}
        return assistant, session is not None


class Handler(BaseHTTPRequestHandler):
    server_version = "SanoChat/1.0"
    protocol_version = "HTTP/1.1"

    # ---------------------------------------------------------------- plumbing
    def log_message(self, fmt, *args):
        sys.stderr.write("[chat] " + (fmt % args) + "\n")

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        raw = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _json(self, code, payload):
        self._send(code, json.dumps(payload, ensure_ascii=False))

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    # -------------------------------------------------------------------- HTTP
    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, INDEX_HTML, "text/html; charset=utf-8")
        elif path == "/api/health":
            return self._health()
        elif path == "/api/history":
            return self._history()
        elif path == "/api/state":
            return self._state()
        elif path == "/api/status":
            self._json(200, {
                "kb_ready": config.CHUNKS_PATH.exists() and config.INDEX_PATH.exists(),
                "kb_chunks": _kb_chunks(),
                "default_model": config.LLM_MODEL,
                "llm": {
                    "configured": config.llm_configured(),
                    "status": "configured" if config.llm_configured() else "not_configured",
                    "host": _host(config.LLM_BASE_URL),
                    "model": config.LLM_MODEL if config.llm_configured() else "",
                    "key_set": bool(config.LLM_API_KEY),
                },
                "python": sys.version.split()[0],
            })
        elif path == "/api/example-answers":
            if EXAMPLE_ANSWERS.exists():
                self._json(200, json.loads(EXAMPLE_ANSWERS.read_text(encoding="utf-8")))
            else:
                self._json(404, {"error": "example answers file not found"})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            payload = self._body()
        except (ValueError, UnicodeDecodeError) as exc:
            return self._json(400, {"error": f"bad JSON body: {exc}"})

        if path == "/api/chat":
            return self._chat(payload)
        if path == "/api/test":
            return self._test(payload)
        if path == "/api/reset":
            sid = str(payload.get("sid") or "default")
            with _sessions_lock:
                _sessions.pop(sid, None)
            return self._json(200, {"ok": True})
        self._json(404, {"error": "not found"})

    # ------------------------------------------------------------------ routes
    def _chat(self, payload):
        message = str(payload.get("message") or "").strip()
        if not message:
            return self._json(400, {"error": "empty message"})
        sid = str(payload.get("sid") or "default")
        cfg = _clean_config(payload.get("config"))
        responses = payload.get("responses") or None

        assistant, rebuilt = get_session(sid, cfg)
        # Snapshot before the turn: a failed LLM call has already observed the
        # message, and the scripted fallback must not observe it a second time.
        pristine_state = copy.deepcopy(assistant.state)
        try:
            result = assistant.respond(message, responses=responses,
                                     conversation_id=sid)
        except llm.LLMError as exc:
            # Never leave the user with a dead end: answer with the scripted,
            # context-aware path and report the safe status. Start from the
            # pristine state so the turn is counted exactly once.
            status = llm.status_from_error(exc)
            fallback = SanoAssistant(
                retriever=assistant.retriever,
                history=list(assistant.history),
                allow_env_client=False,
                state=pristine_state,
                support_state=dict(assistant.support_state),
                support_turns=assistant.support_turns,
            )
            # Let the scripted path name the real cause in its own note; the
            # safe status is appended once, never the raw provider response.
            fallback._turn_llm_error_status = status
            result = fallback.respond(message, responses=responses,
                                     conversation_id=sid)
            result.llm_status = status
            result.fallback_used = True
            assistant.history = fallback.history
            assistant.state = fallback.state
            assistant.support_state = fallback.support_state
            assistant.support_turns = fallback.support_turns
            assistant.last_llm_status = status
        except Exception:  # pragma: no cover - surfaced to the browser
            return self._json(500, {"error": "Internal server error while processing message."})

        out = result.as_dict()
        out["rebuilt"] = rebuilt
        self._json(200, out)

    def _test(self, payload):
        cfg = _clean_config(payload.get("config"))
        source = "browser settings"
        if not cfg["base_url"]:
            # Nothing typed in the drawer: fall back to the server's .env so the
            # button tests the endpoint the CLI is actually using.
            from_env = server_llm_config()
            if from_env:
                cfg, source = from_env, "server .env"
        if not cfg["base_url"]:
            return self._json(200, {
                "ok": False,
                "status": "not_configured",
                "detail": "No language model endpoint is configured — using context-aware offline fallback.",
            })
        try:
            client = llm.OpenAICompatibleClient(
                base_url=cfg["base_url"],
                api_key=cfg["api_key"],
                model=cfg["model"] or config.LLM_MODEL,
                timeout=45,
            )
            result = client.chat(
                [{"role": "user", "content": "Reply with exactly: ok"}],
                max_tokens=8,
                retries=0,
            )
            return self._json(200, {
                "ok": True,
                "status": "available",
                "source": source,
                "model": result.model,
                "latency_s": result.latency_s,
                "reply": result.text[:120],
            })
        except llm.LLMError as exc:
            err_status = llm.status_from_error(exc)
            return self._json(200, {
                "ok": False,
                "status": err_status,
                "detail": llm.safe_status_message(err_status),
            })
        except Exception:
            return self._json(200, {
                "ok": False,
                "status": "provider_outage",
                "detail": llm.safe_status_message("provider_outage"),
            })


    def _health(self):
        cfg = server_llm_config() or {}
        kb_ready = config.CHUNKS_PATH.exists() and config.INDEX_PATH.exists()
        llm_ok = False
        llm_status = "not_configured"
        detail = llm.safe_status_message("not_configured")
        model = cfg.get("model") or (config.LLM_MODEL if cfg.get("base_url") else "")
        if cfg.get("base_url"):
            try:
                # Use the same rotating client the assistant uses, so the header
                # does not report an outage while a fallback model is answering.
                client = llm.build_client() or llm.OpenAICompatibleClient(
                    base_url=cfg["base_url"],
                    api_key=cfg.get("api_key", ""),
                    model=model,
                    timeout=15,
                )
                r = client.chat(
                    [{"role": "user", "content": "Reply with exactly: ok"}],
                    max_tokens=4, retries=0,
                )
                llm_ok = True
                llm_status = "available"
                model = r.model
                detail = f"{r.model} connected ({r.latency_s}s)"
            except llm.LLMError as exc:
                llm_status = llm.status_from_error(exc)
                detail = llm.safe_status_message(llm_status)
            except Exception:
                llm_status = "provider_outage"
                detail = llm.safe_status_message("provider_outage")
        status = "ok" if kb_ready else "degraded"
        self._json(200, {
            "status": status,
            "kb_ready": kb_ready,
            "kb_chunks": _kb_chunks(),
            "llm": {
                "ok": llm_ok,
                "status": llm_status,
                "configured": bool(cfg.get("base_url")),
                "model": model,
                "detail": detail,
            },
        })

    def _sid_from_query(self):
        from urllib.parse import parse_qs, urlparse
        qs = parse_qs(urlparse(self.path).query)
        return str((qs.get("sid") or ["default"])[0])

    def _cfg_for_sid(self, sid):
        cfg = server_llm_config()
        if cfg is None:
            cfg = {"base_url": "", "api_key": "", "model": "", "temperature": None}
        return cfg

    def _existing_session(self, sid):
        """Return the live session for sid, or build one with server config.

        Do not rebuild an existing session: the browser may have used a
        different endpoint config, and re-creating it would lose conversation
        state and history.
        """
        with _sessions_lock:
            session = _sessions.get(sid)
        if session is not None:
            return session["assistant"]
        return get_session(sid, self._cfg_for_sid(sid))[0]

    def _history(self):
        sid = self._sid_from_query()
        assistant = self._existing_session(sid)
        self._json(200, {
            "conversation_id": sid,
            "messages": list(assistant.history),
            "turn": assistant.state.turn,
        })

    def _state(self):
        sid = self._sid_from_query()
        assistant = self._existing_session(sid)
        llm_status = getattr(assistant, "last_llm_status", None) or (
            "available" if assistant.client is not None
            else ("not_configured" if not config.llm_configured() else "unavailable")
        )
        self._json(200, {
            "conversation_id": sid,
            "state": assistant.state.as_dict(),
            "llm_status": llm_status,
        })

def _kb_chunks():
    if not config.MANIFEST_PATH.exists():
        return 0
    try:
        return json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8")).get(
            "chunks", 0
        )
    except (ValueError, OSError):
        return 0


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SANO — local chat</title>
<style>
  :root {
    --bg:#0b1220; --panel:#111a2c; --panel-2:#16223a; --line:#22304b;
    --text:#e8eefc; --muted:#93a4c3; --accent:#4f9cff; --accent-2:#2f6fd0;
    --user:#1d4ed8; --ok:#37c98a; --warn:#f0b64a; --bad:#ff6b6b;
  }
  * { box-sizing:border-box; }
  body {
    margin:0; background:var(--bg); color:var(--text);
    font:15px/1.6 -apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
    height:100vh; display:flex; flex-direction:column;
  }
  header {
    display:flex; align-items:center; gap:12px; padding:12px 18px;
    border-bottom:1px solid var(--line); background:var(--panel);
  }
  header h1 { font-size:16px; margin:0; letter-spacing:.4px; }
  header .sub { color:var(--muted); font-size:12px; }
  .pill {
    margin-left:auto; font-size:12px; padding:4px 10px; border-radius:999px;
    border:1px solid var(--line); color:var(--muted); white-space:nowrap;
  }
  .pill.live { color:var(--ok); border-color:#1f5c43; }
  .pill.warn { color:var(--warn); border-color:#6e531b; }
  .pill.bad { color:var(--bad); border-color:#6b2626; }
  button {
    font:inherit; cursor:pointer; border-radius:8px; border:1px solid var(--line);
    background:var(--panel-2); color:var(--text); padding:7px 13px;
  }
  button:hover { border-color:var(--accent); }
  button.primary { background:var(--accent); border-color:var(--accent); color:#04101f; font-weight:600; }
  button.primary:disabled { opacity:.5; cursor:wait; }
  #log { flex:1; overflow-y:auto; padding:22px; display:flex; flex-direction:column; gap:16px; }
  .msg { max-width:min(780px,92%); }
  .msg .who { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.7px; margin-bottom:4px; }
  .msg .bubble {
    padding:12px 15px; border-radius:12px; background:var(--panel); border:1px solid var(--line);
    white-space:pre-wrap; word-wrap:break-word;
  }
  .msg.user { align-self:flex-end; }
  .msg.user .bubble { background:var(--user); border-color:#2b5bd6; }
  .msg.user .who { text-align:right; }
  .msg .bubble p { margin:0 0 10px; }
  .msg .bubble p:last-child { margin:0; }
  .msg .bubble ul { margin:6px 0 10px; padding-inline-start:20px; }
  .meta { margin-top:6px; font-size:11.5px; color:var(--muted); }
  .meta .bad { color:var(--bad); }
  .src { margin-top:8px; font-size:12px; color:var(--muted); }
  .src summary { cursor:pointer; }
  .src ol { margin:6px 0 0; padding-inline-start:20px; }
  .src li { margin-bottom:3px; }
  .notice { color:var(--warn); font-size:12px; margin-top:6px; }
  footer { border-top:1px solid var(--line); background:var(--panel); padding:12px 18px; }
  .composer { display:flex; gap:10px; align-items:flex-end; max-width:1100px; margin:0 auto; }
  textarea {
    flex:1; resize:none; min-height:48px; max-height:180px; padding:12px 14px;
    border-radius:10px; border:1px solid var(--line); background:var(--panel-2);
    color:var(--text); font:inherit;
  }
  textarea:focus, input:focus, select:focus { outline:none; border-color:var(--accent); }
  .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; font-size:12.5px; color:var(--muted); }
  .chips { display:flex; gap:8px; flex-wrap:wrap; max-width:1100px; margin:0 auto 10px; }
  .chips button { font-size:12.5px; padding:5px 11px; color:var(--muted); }
  #drawer {
    position:fixed; inset:0 0 0 auto; width:min(430px,100%); background:var(--panel);
    border-left:1px solid var(--line); transform:translateX(100%); transition:transform .2s;
    padding:20px; overflow-y:auto; z-index:10; display:flex; flex-direction:column; gap:14px;
  }
  #drawer.open { transform:none; }
  #drawer h2 { font-size:15px; margin:0; }
  #drawer label { font-size:12px; color:var(--muted); display:block; margin-bottom:5px; }
  #drawer input, #drawer select {
    width:100%; padding:9px 11px; border-radius:8px; border:1px solid var(--line);
    background:var(--panel-2); color:var(--text); font:inherit;
  }
  #drawer .hint { font-size:11.5px; color:var(--muted); }
  #test-out { font-size:12.5px; min-height:18px; }
  .spinner { display:inline-block; width:9px; height:9px; border-radius:50%; background:var(--accent); animation:pulse 1s infinite; }
  @keyframes pulse { 50% { opacity:.2; } }
</style>
</head>
<body>
<header>
  <h1>SANO</h1>
  <span class="sub">knowledge-grounded support chat — local test build</span>
  <span class="pill" id="mode">offline fallback</span>
  <button id="gear" title="LLM settings">Settings</button>
</header>

<div id="log"></div>

<footer>
  <div class="chips" id="chips"></div>
  <div class="composer">
    <textarea id="input" rows="1" placeholder="Ask in English or Arabic…  (Enter to send, Shift+Enter for a new line)"></textarea>
    <button class="primary" id="send">Send</button>
  </div>
  <div class="row" style="max-width:1100px;margin:8px auto 0">
    <label style="display:flex;gap:6px;align-items:center;cursor:pointer">
      <input type="checkbox" id="attach"> attach the sample DASS-42 answers (shows questionnaire estimates)
    </label>
    <button id="clear" style="margin-left:auto;font-size:12px;padding:3px 9px">New chat</button>
  </div>
</footer>

<div id="drawer">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <h2>Model connection</h2>
    <button id="close">Close</button>
  </div>
  <div>
    <label for="preset">Provider</label>
    <select id="preset">
      <option value="groq">Groq — Qwen (free tier)</option>
      <option value="google">Google AI Studio — free tier</option>
      <option value="openrouter">OpenRouter</option>
      <option value="ollama">Ollama / LM Studio (local, no key)</option>
      <option value="custom">Custom OpenAI-compatible</option>
    </select>
  </div>
  <div>
    <label for="base">Base URL</label>
    <input id="base" placeholder="https://api.groq.com/openai/v1">
  </div>
  <div>
    <label for="model">Model</label>
    <input id="model" placeholder="qwen/qwen3.8-27b">
  </div>
  <div>
    <label for="key">API key</label>
    <input id="key" type="password" placeholder="paste the provider key">
    <div class="hint" style="margin-top:5px">Kept in this browser's localStorage and sent only to this
      local server — never written into the page or a log. Leave empty for local models. To use the same
      endpoint from the CLI, put SANO_LLM_BASE_URL / SANO_LLM_API_KEY / SANO_LLM_MODEL in a git-ignored
      .env file (see .env.example) and restart. A 402 answer means the provider account is out of
      inference credits, not that the key is wrong; a 429 on Groq means the free-tier rate or daily
      token quota for that model is used up.</div>
  </div>
  <div style="display:flex;gap:8px">
    <button class="primary" id="save">Save</button>
    <button id="test">Test connection</button>
  </div>
  <div id="test-out"></div>
  <div class="hint" id="kb"></div>
</div>

<script>
const $ = (id) => document.getElementById(id);
const store = {
  base: localStorage.getItem("sano.base") || "",
  key: localStorage.getItem("sano.key") || "",
  model: localStorage.getItem("sano.model") || "",
};
const PRESETS = {
  groq:       { base: "https://api.groq.com/openai/v1", model: "qwen/qwen3.8-27b" },
  google:     { base: "https://generativelanguage.googleapis.com/v1beta/openai", model: "gemini-2.5-flash" },
  openrouter: { base: "https://openrouter.ai/api/v1", model: "meta-llama/llama-3.3-70b-instruct:free" },
  ollama:     { base: "http://127.0.0.1:11434/v1", model: "qwen3:4b" },
  custom:     { base: "", model: "" },
};
const sid = localStorage.getItem("sano.sid") || (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2));
localStorage.setItem("sano.sid", sid);

const log = $("log");
let busy = false;
let serverModel = "";

function applyLlmStatus(status, modelName) {
  const pill = $("mode");
  const labelModel = modelName || store.model || serverModel || "model";
  if (status === "available") {
    pill.textContent = "LLM: " + labelModel + " (connected)";
    pill.className = "pill live";
  } else if (status === "daily_quota_exhausted") {
    pill.textContent = "LLM: daily quota exhausted (fallback active)";
    pill.className = "pill warn";
  } else if (status === "rate_limited") {
    pill.textContent = "LLM: rate limited (fallback active)";
    pill.className = "pill warn";
  } else if (status === "authentication_failed") {
    pill.textContent = "LLM: auth failed (fallback active)";
    pill.className = "pill bad";
  } else if (status === "provider_outage" || status === "unavailable") {
    pill.textContent = "LLM: provider outage (fallback active)";
    pill.className = "pill warn";
  } else if (status === "bypassed") {
    pill.textContent = "Safety mode active";
    pill.className = "pill warn";
  } else {
    pill.textContent = "offline fallback (not configured)";
    pill.className = "pill";
  }
}

function esc(s) {
  return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}
function render(text) {
  const lines = esc(text).split(/\n{2,}/);
  return lines.map(block => {
    const trimmed = block.trim();
    if (!trimmed) return "";
    const items = trimmed.split(/\n/).filter(l => /^\s*[-*•]\s+/.test(l));
    if (items.length && items.length === trimmed.split(/\n/).length) {
      return "<ul>" + items.map(l => "<li>" + l.replace(/^\s*[-*•]\s+/, "").replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>") + "</li>").join("") + "</ul>";
    }
    return "<p>" + trimmed.replace(/\n/g, "<br>").replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>") + "</p>";
  }).join("");
}
function config() { return { base_url: store.base, api_key: store.key, model: store.model }; }

function addUser(text) {
  const el = document.createElement("div");
  el.className = "msg user";
  el.innerHTML = '<div class="who">you</div><div class="bubble"></div>';
  el.querySelector(".bubble").textContent = text;
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
}
function addBot(data, seconds) {
  const el = document.createElement("div");
  el.className = "msg";
  const direct = data.severity && data.severity.direct_scores;
  let sev = "";
  if (direct) {
    sev = Object.entries(direct).map(([k, v]) =>
      k + ": " + v.score + "/42 → " + v.band).join(" · ");
  }
  const est = data.severity && data.severity.model_estimates;
  const estText = est && est.length
    ? est.map(e => e.target + " ≈ " + e.label + " (" + Math.round(e.confidence * 100) + "%)").join(" · ")
    : "";
  const validSources = (data.sources || []).filter((s) => s && s.citation && String(s.citation).trim());
  const sources = validSources.map((s, i) =>
    "<li>[" + (i + 1) + "] " + esc(s.citation) + " — score " + s.score + "</li>").join("");
  const notes = (data.notes || []).map(n => '<div class="notice">' + esc(n) + "</div>").join("");
  el.innerHTML =
    '<div class="who">SANO</div><div class="bubble">' + render(data.answer || "") + "</div>" +
    '<div class="meta">' + esc(data.generator || "") +
      (data.latency_s != null ? " · " + data.latency_s + "s" : "") +
      (seconds && !data.latency_s ? " · " + seconds + "s" : "") +
      " · safety=" + esc((data.state && data.state.safety_status) || data.safety_level || "ok") +
      (data.llm_status ? " · llm=" + esc(data.llm_status) : "") +
      (sev ? ' · <span>' + esc(sev) + "</span>" : "") +
      (estText ? '<div class="src">' + esc(estText) + " — not a diagnosis</div>" : "") +
    "</div>" +
    (sources ? '<details class="src"><summary>' + validSources.length +
      " sources</summary><ol>" + sources + "</ol></details>" : "") +
    notes;
  if (data.llm_status) applyLlmStatus(data.llm_status);
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
}
function addPending() {
  const el = document.createElement("div");
  el.className = "msg";
  el.id = "pending";
  el.innerHTML = '<div class="who">SANO</div><div class="bubble"><span class="spinner"></span> thinking…</div>';
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
}
function dropPending() { const p = $("pending"); if (p) p.remove(); }

async function send() {
  const text = $("input").value.trim();
  if (!text || busy) return;
  busy = true; $("send").disabled = true; $("input").value = ""; autosize();
  addUser(text);
  addPending();
  const started = Date.now();
  let responses = null;
  if ($("attach").checked) {
    try { responses = await (await fetch("/api/example-answers")).json(); } catch (e) {}
  }
  try {
    const res = await fetch("/api/chat", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sid, message: text, config: config(), responses }),
    });
    const data = await res.json();
    dropPending();
    if (!res.ok || data.error) {
      const el = document.createElement("div");
      el.className = "msg";
      el.innerHTML = '<div class="who">SANO</div><div class="bubble bad">' +
        esc(data.error || ("HTTP " + res.status)) + "</div>";
      log.appendChild(el);
    } else {
      addBot(data, ((Date.now() - started) / 1000).toFixed(1));
    }
  } catch (err) {
    dropPending();
    const el = document.createElement("div");
    el.className = "msg";
    el.innerHTML = '<div class="who">SANO</div><div class="bubble bad">' + esc(String(err)) + "</div>";
    log.appendChild(el);
  } finally {
    busy = false; $("send").disabled = false; $("input").focus();
  }
}

function autosize() {
  const t = $("input");
  t.style.height = "auto";
  t.style.height = Math.min(t.scrollHeight, 180) + "px";
}

/* ---- settings ---- */
function openDrawer() {
  $("base").value = store.base; $("key").value = store.key; $("model").value = store.model;
  const match = Object.entries(PRESETS).find(([k, p]) => p.base && p.base === store.base);
  $("preset").value = match ? match[0] : "custom";
  $("drawer").classList.add("open");
}
function closeDrawer() { $("drawer").classList.remove("open"); }
function applyPreset() {
  const p = PRESETS[$("preset").value];
  if (p.base) { $("base").value = p.base; $("model").value = p.model; }
}
function saveSettings() {
  store.base = $("base").value.trim().replace(/\/+$/, "");
  store.key = $("key").value.trim();
  store.model = $("model").value.trim();
  localStorage.setItem("sano.base", store.base);
  localStorage.setItem("sano.key", store.key);
  localStorage.setItem("sano.model", store.model);
  updateMode();
  $("test-out").textContent = "Saved. New messages use this setting.";
  $("test-out").style.color = "var(--ok)";
}
function updateMode() {
  const pill = $("mode");
  if (store.base) {
    pill.textContent = "LLM: " + (store.model || "default");
    pill.className = "pill live";
  } else {
    pill.textContent = "offline fallback (no key)";
    pill.className = "pill";
  }
}
async function testConnection() {
  const out = $("test-out");
  out.textContent = "testing…"; out.style.color = "var(--muted)";
  try {
    const res = await fetch("/api/test", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ config: {
        base_url: $("base").value.trim().replace(/\/+$/, ""),
        api_key: $("key").value.trim(),
        model: $("model").value.trim(),
      }}),
    });
    const data = await res.json();
    if (data.ok) {
      out.textContent = "Connected: " + data.model + " replied in " + data.latency_s + "s (" + data.reply + ")";
      out.style.color = "var(--ok)";
      applyLlmStatus("available", data.model);
    } else {
      out.textContent = data.detail || "failed";
      out.style.color = "var(--bad)";
      if (data.status) applyLlmStatus(data.status);
    }
  } catch (err) {
    out.textContent = String(err); out.style.color = "var(--bad)";
  }
}
async function newChat() {
  await fetch("/api/reset", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sid }) });
  log.innerHTML = "";
  greet();
}

const SUGGESTIONS = [
  "What are common symptoms of anxiety?",
  "How can I sleep better when I'm stressed?",
  "ما هي أعراض الاكتئاب؟",
  "I keep having panic attacks at night",
  "How do I support a friend who is depressed?",
  "أنا بقالي فترة حاسس إني مخنوق ومش طايق أعمل أي حاجة",
];
function greet() {
  addBot({
    answer: "Hi — I'm SANO. I answer from a local mental-health knowledge base and cite the sources. " +
            "Open Settings to plug in an LLM key; without one I give short scripted replies and say so.\n\n" +
            "This is general information and a self-report severity estimate, not a diagnosis or emergency service.",
    generator: "system", latency_s: null, safety_level: "ok",
  });
}
function buildChips() {
  $("chips").innerHTML = "";
  SUGGESTIONS.forEach(q => {
    const b = document.createElement("button");
    b.textContent = q.length > 34 ? q.slice(0, 32) + "…" : q;
    b.title = q;
    b.onclick = () => { $("input").value = q; send(); };
    $("chips").appendChild(b);
  });
}

$("send").onclick = send;
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
});
$("input").addEventListener("input", autosize);
$("gear").onclick = openDrawer;
$("close").onclick = closeDrawer;
$("preset").onchange = applyPreset;
$("save").onclick = saveSettings;
$("test").onclick = async () => { saveSettings(); await testConnection(); };
$("clear").onclick = newChat;

updateMode();
buildChips();
greet();
fetch("/api/status").then(r => r.json()).then(d => {
  $("kb").textContent = "Knowledge base: " + (d.kb_ready ? d.kb_chunks + " chunks indexed" : "not built — run python -m sano.rag.index") +
    " · Python " + d.python;
  if (d.llm && d.llm.model) serverModel = d.llm.model;
}).catch(() => {});
fetch("/api/health").then(r => r.json()).then(h => {
  if (!store.base && h.llm) {
    applyLlmStatus(h.llm.status || (h.llm.ok ? "available" : "not_configured"), h.llm.model || serverModel);
  }
}).catch(() => {});
</script>
</body>
</html>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(prog="backend.chat")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--pid-file", default="")
    args = parser.parse_args(argv)

    if not config.INDEX_PATH.exists():
        print("warning: knowledge base not built; run: python -m sano.rag.index",
              file=sys.stderr)

    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as exc:
        print(f"error: cannot bind {args.host}:{args.port} ({exc}). "
              f"Try --port {args.port + 1}.", file=sys.stderr)
        return 1

    url = f"http://{args.host}:{args.port}"
    if args.pid_file:
        Path(args.pid_file).write_text(str(os.getpid()), encoding="utf-8")
    print(f"SANO chat ready at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
