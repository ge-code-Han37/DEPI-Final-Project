"""Thin web front-end over SANO.

Serves the static chat UI on ``/`` and exposes:
  * ``GET /api/health`` — configuration and KB availability check
  * ``GET /api/conversations`` — recent conversations from the database
  * ``GET /api/conversations/<id>`` — messages and state for one conversation
  * ``POST /api/chat`` — send a message and receive a structured reply
  * ``POST /api/conversations/<id>/reset`` — clear stored turns and start fresh

All conversation persistence, memory, safety, retrieval, and assessment logic
live in ``backend.app`` and ``ai.*``; this module only speaks HTTP and JSON.
"""

import json
import os
import uuid
from pathlib import Path
from urllib.parse import parse_qs

from backend import config
from backend.app import ChatStore, ConversationState, build_assistant, chat as sano_chat
from backend.db import init_db

ROOT = Path(__file__).resolve().parent.parent
UI_DIRS = [
    ROOT / "frontend" / "webui",
    ROOT / "web",
]


def _error_payload(code, message, status=400, detail=None):
    err = {"code": code, "message": message}
    if detail:
        err["detail"] = detail
    return status, {"error": err}


class SanoWebService:
    """HTTP-agnostic application service wrapping ``backend.app``."""

    def __init__(self, store=None, assistant=None, db_path=None):
        self.db_path = db_path or config.DB_PATH
        init_db(self.db_path)
        self.store = store if store is not None else ChatStore(self.db_path)
        self.assistant = assistant

    def _get_assistant(self):
        if self.assistant is None:
            self.assistant = build_assistant()
        return self.assistant

    def health(self):
        assistant = self._get_assistant()
        kb_ready = assistant.retriever is not None
        llm_configured = config.llm_configured()
        llm_status = getattr(assistant, "last_llm_status", None) or (
            "available" if getattr(assistant, "client", None) is not None
            else ("not_configured" if not llm_configured else "unavailable")
        )
        return 200, {
            "status": "ok",
            "kb_ready": kb_ready,
            "llm_configured": llm_configured,
            "llm_status": llm_status,
            "db_path": str(self.db_path),
        }

    def list_conversations(self, limit=30):
        try:
            limit_int = max(1, min(int(limit), 100))
        except (TypeError, ValueError):
            limit_int = 30
        return 200, {"conversations": self.store.list_conversations(limit=limit_int)}

    def get_conversation(self, conversation_id):
        if not conversation_id or not str(conversation_id).strip():
            return _error_payload("invalid_id", "Conversation id is required.", 400)
        conv = self.store.get_conversation(str(conversation_id).strip())
        if conv is None:
            return _error_payload("not_found", "Conversation not found.", 404)
        return 200, conv

    def reset_conversation(self, conversation_id):
        if not conversation_id or not str(conversation_id).strip():
            return _error_payload("invalid_id", "Conversation id is required.", 400)
        cid = str(conversation_id).strip()
        if self.store.get_conversation(cid) is None:
            return _error_payload("not_found", "Conversation not found.", 404)
        self.store.reset_conversation(cid)
        if self.assistant is not None and getattr(self.assistant, "conversation_id", None) == cid:
            self.assistant.state = ConversationState()
            self.assistant.history = []
            self.assistant.support_state = {}
            self.assistant.support_turns = 0
        return 200, {
            "conversation_id": cid,
            "reset": True,
            "messages": [],
            "state": ConversationState().as_dict(),
        }

    def chat(self, body):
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

        assistant = self._get_assistant()
        conv_id, reply = sano_chat(
            message,
            conversation_id=conversation_id,
            responses=responses,
            demographics=demographics,
            remember=remember,
            assistant=assistant,
            store=self.store,
        )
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
        payload = {
            "conversation_id": conv_id,
            "message_id": reply.get("message_id") or str(uuid.uuid4()),
            "reply": reply["answer"],
            "answer": reply["answer"],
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
            code, data = svc.list_conversations(limit=limit)
            return _json_response(start_response, code, data)

        if path.startswith("/api/conversations/") and path.endswith("/reset"):
            if method != "POST":
                return _json_response(start_response, 405, {"error": {"code": "method_not_allowed", "message": "Use POST."}})
            conv_id = path[len("/api/conversations/"):-len("/reset")].strip("/")
            code, data = svc.reset_conversation(conv_id)
            return _json_response(start_response, code, data)

        if path.startswith("/api/conversations/"):
            if method != "GET":
                return _json_response(start_response, 405, {"error": {"code": "method_not_allowed", "message": "Use GET."}})
            conv_id = path[len("/api/conversations/"):].strip("/")
            code, data = svc.get_conversation(conv_id)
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
            code, data = svc.chat(body)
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