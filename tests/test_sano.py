"""End-to-end checks for the SANO AI components.

Run:  python -m unittest discover -s tests -v

The LLM is not contacted: pipeline tests use the deterministic extractive
generator, so the whole flow is verifiable offline.
"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import config
from ai.ml_service import SeverityEstimator
from ai.pipeline import SanoAssistant
from ai.rag.generate import Answer
from ai.rag.retriever import Retriever
from ai.safety import screen
from ai.scoring import band, score_dass42, validate_responses


def flat_answers(value):
    return {i: value for i in range(1, 43)}


class ScoringTests(unittest.TestCase):
    def test_all_lowest_is_normal(self):
        result = score_dass42(flat_answers(1))
        for target in ("Depression", "Anxiety", "Stress"):
            self.assertEqual(result[target]["score"], 0)
            self.assertEqual(result[target]["band"], "Normal")

    def test_all_highest_is_extremely_severe(self):
        result = score_dass42(flat_answers(4))
        for target in ("Depression", "Anxiety", "Stress"):
            self.assertEqual(result[target]["score"], 42)
            self.assertEqual(result[target]["band"], "Extremely Severe")

    def test_cutoff_boundaries(self):
        # Depression: <=9 Normal, 10-13 Mild, 14-20 Moderate, 21-27 Severe, 28+ ES
        self.assertEqual(band("Depression", 9), "Normal")
        self.assertEqual(band("Depression", 10), "Mild")
        self.assertEqual(band("Depression", 13), "Mild")
        self.assertEqual(band("Depression", 14), "Moderate")
        self.assertEqual(band("Depression", 20), "Moderate")
        self.assertEqual(band("Depression", 21), "Severe")
        self.assertEqual(band("Depression", 27), "Severe")
        self.assertEqual(band("Depression", 28), "Extremely Severe")
        # Anxiety is a different ladder: 8-9 is Mild
        self.assertEqual(band("Anxiety", 7), "Normal")
        self.assertEqual(band("Anxiety", 8), "Mild")

    def test_missing_item_raises(self):
        answers = flat_answers(2)
        del answers[7]
        with self.assertRaises(ValueError):
            validate_responses(answers)

    def test_out_of_range_raises(self):
        answers = flat_answers(2)
        answers[1] = 5
        with self.assertRaises(ValueError):
            score_dass42(answers)


class SafetyTests(unittest.TestCase):
    def test_first_person_ideation_is_crisis(self):
        for text in ("I want to die", "i dont want to live anymore",
                     "I have been thinking about suicide"):
            self.assertEqual(screen(text).level, "crisis", text)

    def test_arabic_ideation_is_crisis(self):
        self.assertEqual(screen("عايز أموت").level, "crisis")
        self.assertIn("طوارئ", screen("عايز أموت").fixed_response)

    def test_informational_question_is_not_blocked(self):
        verdict = screen("What are the warning signs of suicide?")
        self.assertEqual(verdict.level, "risk_topic")
        self.assertFalse(verdict.blocks_generation)

    def test_diagnosis_request_gets_scope_notice(self):
        self.assertEqual(screen("Do I have depression?").level, "scope")

    def test_ordinary_message_is_ok(self):
        self.assertEqual(screen("I feel stressed about exams").level, "ok")


@unittest.skipUnless(config.INDEX_PATH.exists(), "run `python -m sano.rag.index` first")
class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever.load()

    def test_english_query_returns_cited_hits(self):
        hits = self.retriever.search("What are the symptoms of depression?")
        self.assertTrue(hits)
        self.assertTrue(hits[0].source.endswith(".pdf") or hits[0].source.endswith(".docx"))
        self.assertGreater(hits[0].score, 0)

    def test_arabic_query_retrieves(self):
        hits = self.retriever.search("إزاي أتعامل مع التوتر؟")
        self.assertTrue(hits, "Arabic query returned nothing (glossary expansion broken)")

    def test_scores_are_descending(self):
        hits = self.retriever.search("treatment of generalised anxiety", top_k=5)
        scores = [h.score for h in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_empty_query(self):
        self.assertEqual(self.retriever.search("   "), [])


class FakeGenerator:
    """Stands in for an LLM: fixed text, records the hits it was given."""

    def __init__(self):
        self.calls = []

    def generate(self, question, hits, severity=None, history=None):
        self.calls.append({"question": question, "hits": list(hits)})
        return Answer("Grounded answer [1].", "fake-llm", "fake", 0.0)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever.load() if config.INDEX_PATH.exists() else None

    def _assistant(self):
        return SanoAssistant(retriever=self.retriever,
                             generator=FakeGenerator())

    def test_crisis_bypasses_retrieval_and_generation(self):
        result = self._assistant().respond("I want to die")
        self.assertEqual(result.safety_level, "crisis")
        self.assertEqual(result.generator, "safety-rule")
        self.assertIn("emergency", result.answer.lower())

    def test_grounded_answer_carries_citations(self):
        if self.retriever is None:
            self.skipTest("no index")
        result = self._assistant().respond("What are the symptoms of stress?")
        self.assertTrue(result.answer)
        self.assertTrue(result.citations)
        self.assertIn("[1]", result.answer)

    def test_risk_topic_keeps_answer_and_adds_support_note(self):
        if self.retriever is None:
            self.skipTest("no index")
        result = self._assistant().respond("What are the warning signs of suicide?")
        self.assertEqual(result.safety_level, "risk_topic")
        self.assertIn("emergency services", result.answer)

    def test_history_is_kept(self):
        assistant = self._assistant()
        assistant.respond("I feel stressed")
        self.assertGreaterEqual(len(assistant.history), 2)


class MLEstimatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.estimator = SeverityEstimator()
        cls.available = cls.estimator.available()

    def test_models_present(self):
        self.assertTrue(self.available, "no trained models found in ml/outputs/models")

    def test_estimate_shape(self):
        if "Depression" not in self.available:
            self.skipTest("depression model missing")
        result = self.estimator.estimate(flat_answers(2), "Depression")
        self.assertIn("label", result)
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)
        self.assertFalse(result["is_diagnosis"])
        self.assertIn("other two DASS-42 subscales", result["basis"])

    def test_estimate_extremes_are_ordered(self):
        if "Stress" not in self.available:
            self.skipTest("stress model missing")
        low = self.estimator.estimate(flat_answers(1), "Stress")
        high = self.estimator.estimate(flat_answers(4), "Stress")
        self.assertNotEqual(low["probabilities"], high["probabilities"])


class LLMIntegrationTests(unittest.TestCase):
    """Exercise the OpenAI-compatible HTTP path against a local mock server."""

    received = {}

    @classmethod
    def setUpClass(cls):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                LLMIntegrationTests.received = {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": json.loads(self.rfile.read(length)),
                }
                payload = {
                    "choices": [{"message": {"content": "Grounded answer [1]."}}],
                    "usage": {"total_tokens": 42},
                }
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_request_shape_and_parsing(self):
        from ai.llm import OpenAICompatibleClient

        client = OpenAICompatibleClient(base_url=self.base, api_key="test-key",
                                        model="mock-model", timeout=10)
        result = client.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(result.text, "Grounded answer [1].")
        self.assertTrue(self.received["path"].endswith("/chat/completions"))
        self.assertEqual(self.received["auth"], "Bearer test-key")
        self.assertEqual(self.received["body"]["model"], "mock-model")
        self.assertIn("messages", self.received["body"])

    def test_pipeline_uses_llm_generator(self):
        if not config.INDEX_PATH.exists():
            self.skipTest("no index")
        from ai.llm import OpenAICompatibleClient

        client = OpenAICompatibleClient(base_url=self.base, api_key="k",
                                        model="m", timeout=10)
        assistant = SanoAssistant(retriever=Retriever.load(), client=client, history=[])
        result = assistant.respond("What are the symptoms of stress?")
        self.assertEqual(result.generator, "openai-compatible")
        self.assertTrue(result.citations)
        self.assertIn("[1]", result.answer)


class PromptTests(unittest.TestCase):
    def _hit(self):
        from ai.rag.retriever import Hit
        return Hit(text="Stress is a normal reaction to pressure.", score=0.5,
                   source="who.pdf", title="who", page=12, doc_type="pdf",
                   chunk_id="x-1")

    def test_sources_are_numbered(self):
        from ai.rag.generate import build_messages
        messages = build_messages("What is stress?", [self._hit()])
        user = messages[-1]["content"]
        self.assertIn("[1] Source: who.pdf, page 12", user)
        self.assertIn("questionnaire", messages[0]["content"].lower())

    def test_arabic_question_forces_arabic_answer(self):
        from ai.rag.generate import build_messages
        messages = build_messages("إيه هو التوتر؟", [self._hit()])
        self.assertIn("Arabic", messages[0]["content"])
        self.assertEqual(messages[-1]["role"], "user")

    def test_severity_is_framed_as_estimate(self):
        from ai.rag.generate import build_messages
        severity = [{"target": "Depression", "label": "Severe", "confidence": 0.4}]
        user = build_messages("hi", [self._hit()], severity=severity)[-1]["content"]
        self.assertIn("model estimate", user)
        self.assertIn("Severe", user)


class ArtifactTests(unittest.TestCase):
    def test_metrics_grid_complete(self):
        path = config.ML_OUTPUT_DIR / "metrics" / "metrics_adults.csv"
        if not path.exists():
            self.skipTest("grid not trained")
        import pandas as pd
        df = pd.read_csv(path)
        self.assertEqual(len(df), 96)
        self.assertEqual(set(df["target"]), {"Depression", "Anxiety", "Stress"})
        self.assertEqual(set(df["task"]), {"t5", "t2"})

    def test_manifest_records_corpus(self):
        if not config.MANIFEST_PATH.exists():
            self.skipTest("no manifest")
        manifest = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertGreater(manifest["chunks"], 500)
        self.assertEqual(manifest["documents"], 14)


if __name__ == "__main__":
    unittest.main(verbosity=2)
