"""Live HTTP tests for the OpenAI-compatible client and the settings plumbing.

These run a local HTTP server that speaks the chat-completions shape, so the
real network path (URL, headers, JSON body, response parsing, error mapping)
is exercised without needing a provider key. A real provider is verified
separately by pointing the app at it.
"""

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from backend import config
from ai import llm


class _StubModel(BaseHTTPRequestHandler):
    """Minimal /chat/completions endpoint; behaviour set by class attributes."""

    protocol_version = "HTTP/1.1"
    status = 200
    reply = "a genuinely generated sentence"
    requests: list = []

    def log_message(self, *args):  # keep test output clean
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).requests.append(
            {
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "body": body,
            }
        )
        if type(self).status != 200:
            payload = json.dumps(
                {"error": {"message": "invalid api key provided"}}
            ).encode()
            self.send_response(type(self).status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        payload = json.dumps(
            {
                "model": body.get("model"),
                "choices": [{"message": {"content": type(self).reply}}],
                "usage": {"total_tokens": 12},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _StubModel)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _StubModel.status = 200
        _StubModel.requests = []

    def client(self, api_key="k-test", model="stub-model"):
        return llm.OpenAICompatibleClient(
            base_url=f"http://127.0.0.1:{self.port}/v1",
            api_key=api_key,
            model=model,
            timeout=10,
        )

    def test_request_shape_and_response_parsing(self):
        result = self.client().chat(
            [{"role": "user", "content": "مرحبا"}], max_tokens=32, temperature=0.2
        )
        sent = _StubModel.requests[-1]
        self.assertEqual(sent["path"], "/v1/chat/completions")
        self.assertEqual(sent["auth"], "Bearer k-test")
        self.assertEqual(sent["body"]["model"], "stub-model")
        self.assertEqual(sent["body"]["messages"][0]["content"], "مرحبا")
        self.assertEqual(result.text, "a genuinely generated sentence")
        self.assertEqual(result.model, "stub-model")
        self.assertEqual(result.provider, "openai-compatible")
        self.assertGreaterEqual(result.latency_s, 0)

    def test_auth_failure_names_the_key(self):
        _StubModel.status = 401
        with self.assertRaisesRegex(llm.LLMError, "API key"):
            self.client().chat([{"role": "user", "content": "hi"}])
        # A 401 must not be retried: it cannot succeed on a second attempt.
        self.assertEqual(len(_StubModel.requests), 1)

    def test_out_of_credits_402_is_explained_and_not_retried(self):
        _StubModel.status = 402
        with self.assertRaisesRegex(llm.LLMError, "402 Payment Required"):
            self.client().chat([{"role": "user", "content": "hi"}])
        self.assertEqual(len(_StubModel.requests), 1)

    def test_local_endpoint_sends_no_authorization_header(self):
        self.client(api_key="").chat([{"role": "user", "content": "hi"}])
        self.assertIsNone(_StubModel.requests[-1]["auth"])

    def test_describe_never_includes_the_key(self):
        info = self.client(api_key="super-secret").describe()
        self.assertNotIn("super-secret", json.dumps(info))
        self.assertTrue(info["key_set"])
        self.assertEqual(info["model"], "stub-model")


class FallbackTests(unittest.TestCase):
    def test_scripted_fallback_ignores_the_env_endpoint(self):
        from ai.pipeline import SanoAssistant

        with mock.patch.object(config, "LLM_BASE_URL", "https://api.provider.test/v1"):
            assistant = SanoAssistant(load_kb=False, allow_env_client=False)
        self.assertIsNone(assistant.client)
        self.assertIsNone(assistant.generator)


class ConfigTests(unittest.TestCase):
    def test_dotenv_file_is_loaded_but_never_overrides_the_environment(self):
        values = {
            "SANO_TEST_FROM_FILE": "file-value",
            "SANO_TEST_QUOTED": "quoted value",
            "SANO_TEST_ALREADY_SET": "from-file",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text(
                "\n".join(
                    [
                        "# a comment",
                        "SANO_TEST_FROM_FILE=file-value",
                        'SANO_TEST_QUOTED="quoted value"',
                        "SANO_TEST_ALREADY_SET=from-file",
                    ]
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ, {"SANO_TEST_ALREADY_SET": "from-shell"}, clear=False
            ):
                loaded = config._load_dotenv(path)
                self.assertEqual(os.environ["SANO_TEST_FROM_FILE"], "file-value")
                self.assertEqual(os.environ["SANO_TEST_QUOTED"], "quoted value")
                self.assertEqual(os.environ["SANO_TEST_ALREADY_SET"], "from-shell")
                self.assertEqual(loaded["SANO_TEST_ALREADY_SET"], "from-file")

    def test_endpoint_without_key_counts_as_configured(self):
        with mock.patch.object(config, "LLM_BASE_URL", "http://127.0.0.1:11434/v1"), \
                mock.patch.object(config, "LLM_API_KEY", ""):
            self.assertTrue(config.llm_configured())

    def test_no_endpoint_is_not_configured(self):
        with mock.patch.object(config, "LLM_BASE_URL", ""), \
                mock.patch.object(config, "LLM_API_KEY", "leftover-key"):
            self.assertFalse(config.llm_configured())


class ChatSettingsTests(unittest.TestCase):
    """The Test-connection route falls back to the server's .env."""

    def test_server_config_is_exposed_without_the_key(self):
        from backend import chat

        with mock.patch.object(config, "LLM_BASE_URL", "https://api.groq.com/openai/v1"), \
                mock.patch.object(config, "LLM_API_KEY", "secret-key"), \
                mock.patch.object(config, "LLM_MODEL", "llama-3.3-70b-versatile"):
            cfg = chat.server_llm_config()
        self.assertEqual(cfg["base_url"], "https://api.groq.com/openai/v1")
        self.assertEqual(cfg["model"], "llama-3.3-70b-versatile")
        self.assertEqual(chat._host(cfg["base_url"]), "api.groq.com")
        self.assertNotIn("secret", json.dumps(chat._host(cfg["base_url"])))


if __name__ == "__main__":
    unittest.main()
