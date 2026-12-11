"""SANO web application: accounts, chat, history and well-being dashboard.

    python -m sano.web                 # http://127.0.0.1:8770
    python -m sano.web --port 9000 --no-browser

Standard library only. The pages under ``sano/webui`` are the Sano design
screens wired to this server; every account owns its conversations, messages
and mood check-ins in a local SQLite database (``data/sano.db``).

The assistant itself is the existing pipeline (safety screen, retrieval over
the local knowledge base, grounded generation, citations and the multi-model
failover client), so the web app never re-implements the conversation logic.
"""

from __future__ import annotations

import argparse
import copy
import json
import mimetypes
import os
import re
import sys
import threading
import time
import webbrowser
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import config
from ai import llm
from .accounts import Store
from .notify import send_reset_email, smtp_configured
from ai.pipeline import SanoAssistant

STATIC_DIR = Path(__file__).resolve().parents[1] / "frontend" / "webui"
COOKIE_NAME = "sano_session"
MAX_BODY = 512 * 1024
MAX_MESSAGE = 4000
MAX_NAME = 80
MAX_EMAIL = 254
MAX_PASSWORD = 256
RESET_MINUTES = 30

# Onboarding vocabulary (shared with the pages in sano/webui).
AREAS = {"stress", "anxiety", "low-mood", "rumination", "transitions",
         "sleep", "open-space"}
MOODS = {"calm", "overwhelmed", "anxious", "fatigued", "clarity", "unsure"}
GOALS = {"wind-down", "breathwork", "patterns", "self-talk", "vent"}
FIRST_STEPS = {"winddown", "open"}


class ApiError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


_rate_lock = threading.Lock()
_rate_hits = {}


def rate_limit(key, limit, window=60.0):
    """Refuse more than ``limit`` attempts per ``window`` seconds (per key)."""
    now = time.monotonic()
    with _rate_lock:
        bucket = _rate_hits.setdefault(key, [])
        bucket[:] = [stamp for stamp in bucket if now - stamp < window]
        if len(bucket) >= limit:
            raise ApiError(429, "Too many attempts. Please wait a moment.")
        bucket.append(now)
        if len(_rate_hits) > 4096:
            cutoff = now - 600
            for stale in [k for k, v in _rate_hits.items() if not v or v[-1] < cutoff]:
                _rate_hits.pop(stale, None)


_store = None
_store_lock = threading.Lock()
_retriever = None
_retriever_lock = threading.Lock()
_engines = {}
_engines_lock = threading.Lock()


# --------------------------------------------------------------------- helpers
def store():
    global _store
    with _store_lock:
        if _store is None:
            _store = Store()
        return _store


def shared_retriever():
    global _retriever
    with _retriever_lock:
        if _retriever is None:
            from ai.rag.retriever import Retriever
            _retriever = Retriever.load()
        return _retriever


def make_engine(history=None, memory_context=""):
    history = list(history or [])
    try:
        retriever = shared_retriever()
    except Exception:
        retriever = None
    client = llm.build_client()
    return SanoAssistant(
        retriever=retriever,
        client=client,
        history=history,
        memory_context=memory_context,
    )


def engine_for(user_id, conv_id):
    """Live assistant for a conversation, rebuilt from stored history once."""
    key = (user_id, conv_id)
    with _engines_lock:
        engine = _engines.get(key)
    if engine is not None:
        return engine
    history = store().recent_history(user_id, conv_id, limit=8)
    memory_context = store().recent_cross_chat_memory(
        user_id, exclude_conv_id=conv_id, max_convos=3, max_msgs_per_convo=2
    )
    engine = make_engine(history, memory_context=memory_context)
    with _engines_lock:
        _engines[key] = engine
    return engine


def drop_engine(user_id, conv_id):
    with _engines_lock:
        _engines.pop((user_id, conv_id), None)


def safe_sources(sources):
    out = []
    for item in sources or []:
        if not isinstance(item, dict):
            continue
        citation = str(item.get("citation") or "").strip()
        if not citation:
            continue
        out.append({
            "citation": citation,
            "title": str(item.get("title") or "")[:160],
            "score": item.get("score"),
        })
    return out


# ---------------------------------------------------------------------- server
class Handler(BaseHTTPRequestHandler):
    server_version = "SanoWeb/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("[web] " + (fmt % args) + "\n")

    # ---------------------------------------------------------------- plumbing
    def _send(self, code, body, ctype="application/json; charset=utf-8",
              headers=None):
        raw = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(raw)

    def _json(self, code, payload, headers=None):
        self._send(code, json.dumps(payload, ensure_ascii=False), headers=headers)

    def _body(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ApiError(400, "Invalid Content-Length.")
        if length <= 0:
            return {}
        if length > MAX_BODY:
            raise ApiError(413, "Request body is too large.")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise ApiError(400, "Request body must be valid JSON.")
        if not isinstance(data, dict):
            raise ApiError(400, "Request body must be a JSON object.")
        return data

    def _cookie_token(self):
        raw = self.headers.get("Cookie") or ""
        jar = SimpleCookie()
        try:
            jar.load(raw)
        except Exception:
            return ""
        morsel = jar.get(COOKIE_NAME)
        return morsel.value if morsel else ""

    def _auth_token(self):
        header = self.headers.get("Authorization") or ""
        if header.lower().startswith("bearer "):
            return header[7:].strip()
        return self._cookie_token()

    def _current_user(self):
        token = self._auth_token()
        if not token:
            return None
        user = _store_user(token)
        if user is None:
            return None
        user["_token"] = token
        return user

    def _require_user(self):
        user = self._current_user()
        if user is None:
            raise ApiError(401, "Please sign in to continue.")
        return user

    def _same_origin(self):
        origin = self.headers.get("Origin") or ""
        referer = self.headers.get("Referer") or ""
        host = self.headers.get("Host") or ""
        candidate = origin or referer
        if not candidate:
            return True
        try:
            return urlparse(candidate).netloc.lower() == host.lower()
        except ValueError:
            return False

    def _session_cookie(self, token, days):
        max_age = int(days * 24 * 3600)
        return (
            f"{COOKIE_NAME}={token}; Path=/; HttpOnly; SameSite=Lax; "
            f"Max-Age={max_age}"
        )

    # -------------------------------------------------------------------- GET
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path.startswith("/api/"):
                return self._api_get(path, parse_qs(parsed.query))
            return self._static(path)
        except ApiError as exc:
            self._json(exc.code, {"error": exc.message})
        except Exception:
            self._json(500, {"error": "Internal server error."})

    def _static(self, path):
        page_map = {
            "/": "landing.html",
            "/index.html": "landing.html",
            "/landing": "landing.html",
            "/signin": "signin.html",
            "/signup": "signup.html",
            "/forgot-password": "forgot.html",
            "/reset": "reset.html",
            "/onboarding/support": "onboarding_support.html",
            "/onboarding/emotional": "onboarding_emotional.html",
            "/onboarding/ready": "onboarding_ready.html",
            "/chat": "chat.html",
            "/dashboard": "dashboard.html",
            "/terms": "terms.html",
            "/privacy": "privacy.html",
        }
        if path in page_map:
            target = STATIC_DIR / page_map[path]
            return self._send(200, target.read_bytes(),
                              "text/html; charset=utf-8")
        if path.startswith("/static/"):
            rel = path[len("/static/"):]
            if ".." in rel or rel.startswith("/"):
                raise ApiError(404, "Not found.")
            target = STATIC_DIR / rel
            if target.is_file():
                ctype = mimetypes.guess_type(str(target))[0] or \
                    "application/octet-stream"
                return self._send(200, target.read_bytes(), ctype + "; charset=utf-8"
                                  if ctype.startswith("text/") or ctype.endswith("javascript")
                                  or ctype.endswith("json") else ctype)
        if path == "/favicon.ico":
            target = STATIC_DIR / "favicon.ico"
            if target.is_file():
                return self._send(200, target.read_bytes(), "image/x-icon")
            return self._send(204, b"", "image/x-icon")
        raise ApiError(404, "Not found.")

    def _api_get(self, path, query):
        if path == "/api/status":
            return self._json(200, {
                "kb_ready": config.CHUNKS_PATH.exists() and config.INDEX_PATH.exists(),
                "model": config.LLM_MODEL,
                "llm_configured": config.llm_configured(),
            })
        if path == "/api/health":
            return self._json(200, {
                "status": "ok" if config.INDEX_PATH.exists() else "degraded",
                "kb_ready": config.INDEX_PATH.exists(),
                "llm_configured": config.llm_configured(),
            })
        user = self._require_user()
        if path == "/api/me":
            return self._json(200, {
                "user": _public(user),
                "profile": store().get_profile(user["id"]),
                "stats": store().stats(user["id"], days=30),
            })
        if path == "/api/conversations":
            return self._json(200, {
                "conversations": store().list_conversations(user["id"]),
            })
        match = re.fullmatch(r"/api/conversations/([0-9a-f]{32})", path)
        if match:
            conv_id = match.group(1)
            conversation = store().get_conversation(user["id"], conv_id)
            if conversation is None:
                raise ApiError(404, "Conversation not found.")
            return self._json(200, {
                "conversation": conversation,
                "messages": store().get_messages(user["id"], conv_id),
            })
        if path == "/api/stats":
            days = _int(query.get("days", ["30"])[0], 30, 7, 90)
            return self._json(200, store().stats(user["id"], days=days))
        if path == "/api/export":
            body = json.dumps(store().export_user(user["id"]),
                              ensure_ascii=False, indent=2)
            return self._send(200, body, "application/json; charset=utf-8", {
                "Content-Disposition": 'attachment; filename="sano-export.json"',
            })
        raise ApiError(404, "Not found.")

    # ------------------------------------------------------------------- POST
    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if not self._same_origin():
                raise ApiError(403, "Cross-origin request refused.")
            payload = self._body()
            if path == "/api/auth/signup":
                return self._signup(payload)
            if path == "/api/auth/login":
                return self._login(payload)
            if path == "/api/auth/logout":
                return self._logout()
            if path == "/api/auth/forgot":
                return self._forgot(payload)
            if path == "/api/auth/reset":
                return self._reset(payload)
            user = self._require_user()
            if path == "/api/onboarding":
                return self._onboarding(user, payload)
            if path == "/api/conversations":
                conv = store().create_conversation(
                    user["id"], str(payload.get("title") or "New conversation")
                )
                return self._json(201, {"conversation": conv})
            if path == "/api/chat":
                return self._chat(user, payload)
            if path == "/api/mood":
                mood = str(payload.get("mood") or "").strip()
                if not mood:
                    raise ApiError(400, "A mood label is required.")
                score = _int(payload.get("score"), 60, 0, 100)
                entry = store().add_mood(
                    user["id"], mood, score, str(payload.get("note") or "")
                )
                return self._json(201, {"mood": entry})
            raise ApiError(404, "Not found.")
        except ApiError as exc:
            self._json(exc.code, {"error": exc.message})
        except Exception:
            self._json(500, {"error": "Internal server error."})

    def do_DELETE(self):
        path = urlparse(self.path).path
        try:
            if not self._same_origin():
                raise ApiError(403, "Cross-origin request refused.")
            user = self._require_user()
            match = re.fullmatch(r"/api/conversations/([0-9a-f]{32})", path)
            if not match:
                raise ApiError(404, "Not found.")
            conv_id = match.group(1)
            if not store().delete_conversation(user["id"], conv_id):
                raise ApiError(404, "Conversation not found.")
            drop_engine(user["id"], conv_id)
            return self._json(200, {"ok": True})
        except ApiError as exc:
            self._json(exc.code, {"error": exc.message})
        except Exception:
            self._json(500, {"error": "Internal server error."})

    # ------------------------------------------------------------------- auth
    def _signup(self, payload):
        rate_limit("signup:" + self.client_address[0], 6, 600)
        name = str(payload.get("name") or "").strip()
        email = str(payload.get("email") or "").strip().lower()
        password = str(payload.get("password") or "")
        if not 2 <= len(name) <= MAX_NAME:
            raise ApiError(400, "Please enter your full name.")
        if len(email) > MAX_EMAIL or not re.fullmatch(
                r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            raise ApiError(400, "Please enter a valid email address.")
        if not 8 <= len(password) <= MAX_PASSWORD:
            raise ApiError(400, "Password must be 8 to 256 characters.")
        if store().email_exists(email):
            raise ApiError(409, "An account with this email already exists.")
        user = store().create_user(name, email, password)
        token, _ = store().create_session(user["id"])
        self._json(201, {"user": user}, {
            "Set-Cookie": self._session_cookie(token, 30),
        })

    def _login(self, payload):
        rate_limit("login:" + self.client_address[0], 12, 300)
        email = str(payload.get("email") or "").strip()
        password = str(payload.get("password") or "")
        if len(email) > MAX_EMAIL or len(password) > MAX_PASSWORD:
            raise ApiError(401, "Email or password is incorrect.")
        user = store().authenticate(email, password)
        if user is None:
            raise ApiError(401, "Email or password is incorrect.")
        days = 30 if payload.get("remember", True) else 1
        token, _ = store().create_session(user["id"], days=days)
        self._json(200, {
            "user": user,
            "profile": store().get_profile(user["id"]),
        }, {
            "Set-Cookie": self._session_cookie(token, days),
        })

    def _forgot(self, payload):
        rate_limit("forgot:" + self.client_address[0], 6, 600)
        email = str(payload.get("email") or "").strip().lower()
        if len(email) > MAX_EMAIL or not re.fullmatch(
                r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            raise ApiError(400, "Please enter a valid email address.")
        created = store().create_reset(email, ttl_minutes=RESET_MINUTES)
        delivered = False
        if created is not None:
            token, _user = created
            reset_url = self._reset_url(token)
            try:
                delivered = send_reset_email(
                    email, reset_url, minutes=RESET_MINUTES
                )
            except Exception as exc:
                print(f"[reset] email delivery failed ({exc})", file=sys.stderr)
            if not delivered:
                print(
                    f"[reset] link for {email} (no SMTP configured):\n"
                    f"[reset] {reset_url}",
                    file=sys.stderr,
                    flush=True,
                )
        self._json(200, {
            "ok": True,
            "delivery": "email" if smtp_configured() else "console",
        })

    def _reset(self, payload):
        rate_limit("reset:" + self.client_address[0], 10, 600)
        token = str(payload.get("token") or "").strip()
        password = str(payload.get("password") or "")
        if not token or len(token) > 128:
            raise ApiError(400, "This reset link is invalid or has expired.")
        if not 8 <= len(password) <= MAX_PASSWORD:
            raise ApiError(400, "Password must be 8 to 256 characters.")
        user = store().consume_reset(token, password)
        if user is None:
            raise ApiError(400, "This reset link is invalid or has expired.")
        self._json(200, {"ok": True, "email": user["email"]})

    def _reset_url(self, token):
        base = (os.environ.get("SANO_PUBLIC_URL") or "").strip().rstrip("/")
        if base:
            return f"{base}/reset?token={token}"
        host = (self.headers.get("Host") or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9.\-]+(:[0-9]{1,5})?", host):
            host = "127.0.0.1:8770"
        proto = (self.headers.get("X-Forwarded-Proto") or "").strip().lower()
        scheme = "https" if (proto == "https" or "railway" in host) else "http"
        return f"{scheme}://{host}/reset?token={token}"

    def _onboarding(self, user, payload):
        def choice_list(key, allowed, limit):
            if key not in payload:
                return None
            raw = payload.get(key)
            if not isinstance(raw, list):
                raise ApiError(400, f"{key} must be a list.")
            picked = [str(item) for item in raw if str(item) in allowed]
            return picked[:limit]

        areas = choice_list("areas", AREAS, len(AREAS))
        moods = choice_list("moods", MOODS, len(MOODS))
        goals = choice_list("goals", GOALS, 3)
        first_step = None
        if "first_step" in payload:
            candidate = str(payload.get("first_step") or "")
            if candidate and candidate not in FIRST_STEPS:
                raise ApiError(400, "Unknown first step.")
            first_step = candidate
        complete = payload.get("complete") is True
        profile = store().save_profile(
            user["id"], areas=areas, moods=moods, goals=goals,
            first_step=first_step, complete=complete,
        )
        self._json(200, {"profile": profile})

    def _logout(self):
        token = self._auth_token()
        if token:
            store().delete_session(token)
        self._json(200, {"ok": True}, {
            "Set-Cookie": f"{COOKIE_NAME}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0",
        })

    # ------------------------------------------------------------------- chat
    def _chat(self, user, payload):
        message = str(payload.get("message") or "").strip()
        if not message:
            raise ApiError(400, "Message is empty.")
        if len(message) > MAX_MESSAGE:
            raise ApiError(400, "Message is too long (4000 characters max).")

        responses = payload.get("responses")
        if responses is not None and not isinstance(responses, (list, dict)):
            raise ApiError(400, "Invalid responses format.")

        conv_id = str(payload.get("conversation_id") or "").strip()
        conversation = store().get_conversation(user["id"], conv_id) if conv_id else None
        if conversation is None:
            title = message.replace("\n", " ")[:60]
            conversation = store().create_conversation(user["id"], title or "New conversation")
        conv_id = conversation["id"]

        user_message = store().add_message(
            user["id"], conv_id, "user", message
        )

        engine = engine_for(user["id"], conv_id)
        # Background for this turn: earlier messages related to what they just
        # asked (first), plus the short summary of recent chats.
        try:
            related = store().relevant_past_messages(
                user["id"], message, exclude_conv_id=conv_id
            )
        except Exception:
            related = ""
        background = engine.memory_context or ""
        if related:
            background = (
                "Related things they said earlier:\n" + related
                + ("\n" + background if background else "")
            )
        engine.state.cross_chat_memory = background
        pristine = copy.deepcopy(engine.state)
        try:
            result = engine.respond(
                message,
                responses=responses,
                conversation_id=conv_id,
            )
        except llm.LLMError as exc:
            status = llm.status_from_error(exc)
            fallback = SanoAssistant(
                retriever=engine.retriever,
                history=list(engine.history),
                allow_env_client=False,
                state=pristine,
                support_state=dict(engine.support_state),
                support_turns=engine.support_turns,
                memory_context=engine.memory_context,
            )
            fallback._turn_llm_error_status = status
            result = fallback.respond(
                message,
                responses=responses,
                conversation_id=conv_id,
            )
            result.llm_status = status
            result.fallback_used = True
            engine.history = fallback.history
            engine.state = fallback.state
            engine.support_state = fallback.support_state
            engine.support_turns = fallback.support_turns
            engine.last_llm_status = status

        sources = safe_sources(result.sources)
        reply = store().add_message(
            user["id"], conv_id, "assistant", result.answer,
            sources=sources,
            safety=result.safety_status or result.safety_level,
            llm_status=result.llm_status,
            latency_s=result.latency_s,
        )
        store().touch_conversation(user["id"], conv_id)

        direct_scores = None
        if isinstance(result.severity, dict):
            direct_scores = result.severity.get("direct_scores")

        self._json(200, {
            "conversation_id": conv_id,
            "message": user_message,
            "reply": reply,
            "conversation": store().get_conversation(user["id"], conv_id),
            "llm_status": result.llm_status,
            "fallback_used": result.fallback_used,
            "crisis": result.safety_level == "crisis",
            "language": result.language,
            "stage": result.stage,
            "action": result.action,
            "assessment_status": (result.state or {}).get("assessment", {}).get("status"),
            "direct_scores": direct_scores,
        })


def _store_user(token):
    try:
        return store().user_for_token(token)
    except Exception:
        return None


def _public(user):
    return {
        "id": user["id"],
        "name": user["name"],
        "email": user["email"],
        "created_at": user["created_at"],
    }


def _int(value, default, low, high):
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(low, min(high, number))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="backend.web")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8770)))
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--pid-file", default="")
    args = parser.parse_args(argv)

    if not config.INDEX_PATH.exists():
        print("warning: knowledge base not built; run: python -m sano.rag.index",
              file=sys.stderr)
    try:
        store()
    except Exception as exc:
        print(f"error: cannot open the account database ({exc})", file=sys.stderr)
        return 1

    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as exc:
        print(f"error: cannot bind {args.host}:{args.port} ({exc}). "
              f"Try --port {args.port + 1}.", file=sys.stderr)
        return 1

    url = f"http://{args.host}:{args.port}"
    if args.pid_file:
        Path(args.pid_file).write_text(str(os.getpid()), encoding="utf-8")
    print(f"SANO web ready at {url}  (Ctrl+C to stop)", flush=True)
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