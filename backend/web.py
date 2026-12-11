"""Thin web front-end over SANO.

Serves the static chat UI and exposes HTTP JSON endpoints for health,
conversations, chat messages, and conversation resets using ``backend.accounts``,
``backend.config``, and ``ai.pipeline``.
"""

from __future__ import annotations

import copy
import json
import os
import threading
import uuid
from http.cookies import SimpleCookie
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ai import llm
from ai.pipeline import SanoAssistant
from ai.state import ConversationState
from backend import config
from backend.accounts import Store
from backend.db import init_db

ROOT = Path(__file__).resolve().parent.parent
UI_DIRS = [
    ROOT / "frontend" / "webui",
    ROOT / "web",
]
COOKIE_NAME = "sano_session"


def _error_payload(code, message, status=400, detail=None):
    err = {"code": code, "message": message}
    if detail:
        err["detail"] = detail
    return status, {"error": err}


class SanoWebService:
    """HTTP-agnostic application service over Store and SanoAssistant."""

    def __init__(self, store=None, assistant=None, db_path=None):
        self.db_path = db_path or config.DB_PATH
        init_db(self.db_path)
        self.store = store if store is not None else Store(self.db_path)
        self.assistant = assistant
        self._engines = {}
        self._lock = threading.Lock()
        self._retriever = None

    def _get_retriever(self):
        if self._retriever is not None:
            return self._retriever
        try:
            from ai.rag.retriever import Retriever
            self._retriever = Retriever.load()
        except Exception:
            self._retriever = None
        return self._retriever

    def _build_memory_context(self, user_id, exclude_conv_id=None):
        try:
            if hasattr(self.store, "recent_cross_chat_memory"):
                mem = self.store.recent_cross_chat_memory(
                    user_id, exclude_conv_id=exclude_conv_id, max_convos=5, max_msgs_per_convo=4
                )
                if mem and str(mem).strip():
                    return str(mem).strip()
        except Exception:
            pass
        try:
            convos = self.store.list_conversations(user_id) or []
            snippets = []
            for conv in convos[:5]:
                cid = conv.get("id")
                if not cid or cid == exclude_conv_id:
                    continue
                msgs = self.store.get_messages(user_id, cid) or []
                user_lines = [
                    f"User: {str(m.get('content') or '').strip()}"
                    for m in msgs[-6:]
                    if m.get("role") == "user" and str(m.get("content") or "").strip()
                ]
                if user_lines:
                    snippets.append(f"[{conv.get('title') or 'Previous chat'}]\n" + "\n".join(user_lines[-3:]))
            return "\n\n".join(snippets)
        except Exception:
            return ""

    def _get_assistant(self, user_id="default", conv_id=None):
        if self.assistant is not None and conv_id is None:
            return self.assistant

        key = (user_id, conv_id or "__default__")
        mem_ctx = self._build_memory_context(user_id, exclude_conv_id=conv_id)
        with self._lock:
            engine = self._engines.get(key)
            if engine is not None:
                if mem_ctx:
                    engine.memory_context = mem_ctx
                return engine

        history = []
        try:
            if conv_id and hasattr(self.store, "recent_history"):
                history = self.store.recent_history(user_id, conv_id, limit=8) or []
            elif conv_id and hasattr(self.store, "get_messages"):
                msgs = self.store.get_messages(user_id, conv_id) or []
                history = [
                    {"role": m.get("role", "user"), "content": m.get("content", "")}
                    for m in msgs[-8:]
                    if m.get("content")
                ]
        except Exception:
            history = []

        client = None
        if config.llm_configured():
            try:
                client = llm.build_client()
            except Exception:
                client = None

        engine = SanoAssistant(
            retriever=self._get_retriever(),
            client=client,
            history=history,
            memory_context=mem_ctx,
        )
        with self._lock:
            self._engines[key] = engine
        return engine

    def _resolve_user(self, environ):
        raw_cookie = environ.get("HTTP_COOKIE") or ""
        auth_header = environ.get("HTTP_AUTHORIZATION") or ""
        token = ""
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
        if not token and raw_cookie:
            jar = SimpleCookie()
            try:
                jar.load(raw_cookie)
                morsel = jar.get(COOKIE_NAME)
                if morsel:
                    token = morsel.value
            except Exception:
                token = ""
        if token and hasattr(self.store, "user_for_token"):
            try:
                u = self.store.user_for_token(token)
                if u and u.get("id"):
                    return str(u["id"])
            except Exception:
                pass
        return "default"

    def health(self):
        engine = self._get_assistant()
        kb_ready = getattr(engine, "retriever", None) is not None
        llm_configured = config.llm_configured()
        llm_status = getattr(engine, "last_llm_status", None) or (
            "available" if getattr(engine, "client", None) is not None
            else ("not_configured" if not llm_configured else "unavailable")
        )
        return 200, {
            "status": "ok",
            "kb_ready": kb_ready,
            "llm_configured": llm_configured,
            "llm_status": llm_status,
            "db_path": str(self.db_path),
        }

    def list_conversations(self, limit=30, user_id="default"):
        try:
            limit_int = max(1, min(int(limit), 100))
        except (TypeError, ValueError):
            limit_int = 30
        try:
            convos = self.store.list_conversations(user_id) if hasattr(self.store, "list_conversations") else []
        except TypeError:
            convos = self.store.list_conversations()
        return 200, {"conversations": (convos or [])[:limit_int]}

    def get_conversation(self, conversation_id, user_id="default"):
        if not conversation_id or not str(conversation_id).strip():
            return _error_payload("invalid_id", "Conversation id is required.", 400)
        cid = str(conversation_id).strip()
        try:
            conv = self.store.get_conversation(user_id, cid)
        except TypeError:
            conv = self.store.get_conversation(cid)
        if conv is None:
            return _error_payload("not_found", "Conversation not found.", 404)
        try:
            msgs = self.store.get_messages(user_id, cid)
        except TypeError:
            msgs = self.store.get_messages(cid)
        payload = dict(conv)
        payload.setdefault("id", cid)
        payload.setdefault("messages", msgs or [])
        payload.setdefault("state", ConversationState().as_dict())
        return 200, payload

    def reset_conversation(self, conversation_id, user_id="default"):
        if not conversation_id or not str(conversation_id).strip():
            return _error_payload("invalid_id", "Conversation id is required.", 400)
        cid = str(conversation_id).strip()
        try:
            conv = self.store.get_conversation(user_id, cid)
        except TypeError:
            conv = self.store.get_conversation(cid)
        if conv is None:
            return _error_payload("not_found", "Conversation not found.", 404)
        if hasattr(self.store, "delete_conversation"):
            try:
                self.store.delete_conversation(user_id, cid)
            except TypeError:
                self.store.delete_conversation(cid)
        with self._lock:
            self._engines.pop((user_id, cid), None)
        return 200, {
            "conversation_id": cid,
            "reset": True,
            "messages": [],
            "state": ConversationState().as_dict(),
        }

    def chat(self, body, user_id="default"):
        if not isinstance(body, dict):
            return _error_payload("invalid_json", "Request body must be a JSON object.", 400)

        raw_message = body.get("message")
        if raw_message is not None and not isinstance(raw_message, str):
            return _error_payload("invalid_message", "Message must be a string.", 400)
        message = (raw_message or "").strip()

        responses = body.get("responses")
        if responses is not None:
            if not isinstance(responses, list) or not responses:
                return _error_payload(
                    "invalid_responses",
                    "Questionnaire responses must be a non-empty list.",
                    400,
                )
            try:
                responses = [int(x) for x in responses]
            except (TypeError, ValueError):
                return _error_payload(
                    "invalid_responses",
                    "Questionnaire responses must be integers.",
                    400,
                )
            if not message:
                message = "Here are my questionnaire responses."

        if not message:
            return _error_payload("empty_message", "Please type a message first.", 400)

        raw_cid = body.get("conversation_id")
        if raw_cid is not None and raw_cid != "" and not isinstance(raw_cid, str):
            return _error_payload("invalid_id", "conversation_id must be a string.", 400)
        conversation_id = (raw_cid or "").strip() or None

        demographics = body.get("demographics")
        if demographics is not None and not isinstance(demographics, dict):
            return _error_payload("invalid_demographics", "demographics must be an object.", 400)

        remember = body.get("remember", True)
        if not isinstance(remember, bool):
            return _error_payload("invalid_remember", "remember must be a boolean.", 400)

        conv = None
        if conversation_id:
            try:
                conv = self.store.get_conversation(user_id, conversation_id)
            except TypeError:
                conv = self.store.get_conversation(conversation_id)
        if conv is None:
            title = message.replace("\n", " ")[:60] or "New conversation"
            try:
                conv = self.store.create_conversation(user_id, title)
            except TypeError:
                conv = self.store.create_conversation(title)
        conv_id = conv.get("id") or conversation_id or uuid.uuid4().hex

        if hasattr(self.store, "add_message"):
            try:
                self.store.add_message(user_id, conv_id, "user", message)
            except TypeError:
                self.store.add_message(conv_id, "user", message)

        engine = self._get_assistant(user_id=user_id, conv_id=conv_id)
        pristine = copy.deepcopy(engine.state)
        try:
            res_obj = engine.respond(
                message,
                responses=responses,
                demographics=demographics,
                remember=remember,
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
            res_obj = fallback.respond(
                message,
                responses=responses,
                demographics=demographics,
                remember=remember,
                conversation_id=conv_id,
            )
            res_obj.llm_status = status
            res_obj.fallback_used = True
            engine.history = fallback.history
            engine.state = fallback.state
            engine.support_state = fallback.support_state
            engine.support_turns = fallback.support_turns
            engine.last_llm_status = status

        reply = res_obj.as_dict() if hasattr(res_obj, "as_dict") else dict(res_obj)
        state_dict = reply.get("state") or {}
        crisis_active = bool(
            reply.get("crisis_mode_active", state_dict.get("crisis_mode_active", False))
        )
        safety_level = reply.get("safety_level") or state_dict.get("safety") or "ok"
        if not crisis_active and safety_level == "crisis":
            safety_level = "ok"
        safety_status = reply.get("safety_status") or state_dict.get("safety_status") or (
            "crisis" if crisis_active else "safe"
        )

        if hasattr(self.store, "add_message"):
            try:
                self.store.add_message(
                    user_id,
                    conv_id,
                    "assistant",
                    reply.get("answer", ""),
                    sources=reply.get("sources") or [],
                    safety=safety_status,
                    llm_status=reply.get("llm_status") or "not_configured",
                    latency_s=reply.get("latency_s") or 0.0,
                )
            except TypeError:
                self.store.add_message(conv_id, "assistant", reply.get("answer", ""))
        if hasattr(self.store, "touch_conversation"):
            try:
                self.store.touch_conversation(user_id, conv_id)
            except TypeError:
                pass

        payload = {
            "conversation_id": conv_id,
            "message_id": reply.get("message_id") or str(uuid.uuid4()),
            "reply": reply.get("answer", ""),
            "answer": reply.get("answer", ""),
            "language": reply.get("language", "en"),
            "safety_level": safety_level,
            "safety_status": safety_status,
            "crisis_mode_active": crisis_active,
            "stage": reply.get("stage", ""),
            "conversation_stage": reply.get("conversation_stage") or reply.get("stage", ""),
            "action": reply.get("action", ""),
            "intent": reply.get("intent", ""),
            "intent_category": reply.get("intent_category") or reply.get("intent", ""),
            "detected_domains": reply.get("detected_domains", []),
            "classification": reply.get("classification"),
            "severity": reply.get("severity"),
            "severity_estimate": reply.get("severity_estimate"),
            "confidence": reply.get("confidence"),
            "intervention": reply.get("intervention"),
            "citations": reply.get("citations", []),
            "sources": reply.get("sources", []),
            "generator": reply.get("generator", ""),
            "llm_status": reply.get("llm_status", "not_configured"),
            "fallback_used": bool(reply.get("fallback_used", False)),
            "requires_human_support": bool(reply.get("requires_human_support", False)),
            "latency_s": reply.get("latency_s", 0.0),
            "notes": reply.get("notes", []),
            "state": state_dict,
        }
        return 200, payload


def _resolve_default_page(path):
    clean = path.lstrip("/")
    if path in ("", "/"):
        for ui_dir in UI_DIRS:
            for candidate in ("chat.html", "index.html"):
                if (ui_dir / candidate).is_file():
                    return ui_dir, candidate
    return None, clean


def _static_file(rel_path):
    for ui_dir in UI_DIRS:
        base = ui_dir.resolve()
        target = (base / rel_path).resolve()
        try:
            target.relative_to(base)
        except ValueError:
            continue
        if target.is_file():
            ext = target.suffix.lower()
            ctype = {
                ".html": "text/html; charset=utf-8",
                ".css": "text/css; charset=utf-8",
                ".js": "application/javascript; charset=utf-8",
                ".json": "application/json; charset=utf-8",
                ".svg": "image/svg+xml",
                ".png": "image/png",
            }.get(ext, "application/octet-stream")
            return target.read_bytes(), ctype
    return None


def make_wsgi_app(service=None):
    """Return a standard WSGI application callable."""
    svc = service if service is not None else SanoWebService()

    def _json_response(start_response, status_code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        status_text = {
            200: "200 OK",
            400: "400 Bad Request",
            404: "404 Not Found",
            405: "405 Method Not Allowed",
            500: "500 Internal Server Error",
        }.get(status_code, f"{status_code} OK")
        start_response(status_text, [
            ("Content-Type", "application/json; charset=utf-8"),
            ("Content-Length", str(len(body))),
        ])
        return [body]

    def app(environ, start_response):
        method = (environ.get("REQUEST_METHOD") or "GET").upper()
        path = environ.get("PATH_INFO") or "/"
        user_id = svc._resolve_user(environ)

        if path == "/api/health":
            if method != "GET":
                return _json_response(start_response, 405, {"error": {"code": "method_not_allowed", "message": "Use GET."}})
            code, data = svc.health()
            return _json_response(start_response, code, data)

        if path == "/api/conversations":
            if method != "GET":
                return _json_response(start_response, 405, {"error": {"code": "method_not_allowed", "message": "Use GET."}})
            qs = parse_qs(environ.get("QUERY_STRING") or "")
            limit = qs.get("limit", ["30"])[0]
            code, data = svc.list_conversations(limit=limit, user_id=user_id)
            return _json_response(start_response, code, data)

        if path.startswith("/api/conversations/") and path.endswith("/reset"):
            if method != "POST":
                return _json_response(start_response, 405, {"error": {"code": "method_not_allowed", "message": "Use POST."}})
            conv_id = path[len("/api/conversations/"):-len("/reset")].strip("/")
            code, data = svc.reset_conversation(conv_id, user_id=user_id)
            return _json_response(start_response, code, data)

        if path.startswith("/api/conversations/"):
            if method != "GET":
                return _json_response(start_response, 405, {"error": {"code": "method_not_allowed", "message": "Use GET."}})
            conv_id = path[len("/api/conversations/"):].strip("/")
            code, data = svc.get_conversation(conv_id, user_id=user_id)
            return _json_response(start_response, code, data)

        if path == "/api/chat":
            if method != "POST":
                return _json_response(start_response, 405, {"error": {"code": "method_not_allowed", "message": "Use POST."}})
            try:
                length = int(environ.get("CONTENT_LENGTH") or "0")
            except ValueError:
                length = 0
            raw = environ["wsgi.input"].read(max(0, length))
            try:
                body = json.loads(raw.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                code, data = _error_payload("invalid_json", "Malformed JSON body.", 400)
                return _json_response(start_response, code, data)
            code, data = svc.chat(body, user_id=user_id)
            return _json_response(start_response, code, data)

        if method == "GET":
            _, rel = _resolve_default_page(path)
            static = _static_file(rel)
            if static is not None:
                content, ctype = static
                start_response("200 OK", [
                    ("Content-Type", ctype),
                    ("Content-Length", str(len(content))),
                ])
                return [content]
            if not path.startswith("/api/"):
                _, fallback_rel = _resolve_default_page("/")
                index = _static_file(fallback_rel)
                if index is not None:
                    content, ctype = index
                    start_response("200 OK", [
                        ("Content-Type", ctype),
                        ("Content-Length", str(len(content))),
                    ])
                    return [content]

        return _json_response(start_response, 404, {"error": {"code": "not_found", "message": "Not found."}})

    return app


def run_server(host=None, port=None, service=None):
    from wsgiref.simple_server import make_server

    bind_host = host or os.environ.get("SANO_WEB_HOST", "127.0.0.1")
    bind_port = int(port or os.environ.get("SANO_WEB_PORT", "8000"))
    wsgi_app = make_wsgi_app(service)
    server = make_server(bind_host, bind_port, wsgi_app)
    print(f"SANO web UI running at http://{bind_host}:{bind_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping SANO web server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    run_server()