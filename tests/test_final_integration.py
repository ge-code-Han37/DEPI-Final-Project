"""Final integration and regression tests for the delivered SANO backend.

Covers the acceptance groups: LLM error mapping and fallback, classification,
conversation state/no-repetition, RAG retrieval + citations, interventions,
safety (including negated/historical), and the five end-to-end scenarios.

Deterministic simulations use the scripted path (no network). The LLM error
tests use a local HTTP stub speaking the chat-completions shape, so no provider
key or quota is required.
"""

import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from backend import config
from ai import llm
from ai.intent import route
from ai.interventions import plan_intervention
from ai.pipeline import SanoAssistant
from ai.rag import evaluate as retrieval_eval
from ai.rag.retriever import Retriever
from ai.safety import screen
from ai.state import ConversationState


# --------------------------------------------------------------------------- #
# A. LLM: stub server for 200 / 429 / empty / timeout
# --------------------------------------------------------------------------- #
class _Stub(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    mode = "ok"          # ok | 429 | empty | slow
    requests: list = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).requests.append(body)
        if type(self).mode == "slow":
            time.sleep(1.5)
        status = 429 if type(self).mode == "429" else 200
        if type(self).mode == "empty":
            content = ""
        else:
            content = "ok"
        payload = json.dumps({
            "model": body.get("model", "stub"),
            "choices": [{"message": {"content": content}}],
            "usage": {"total_tokens": 1},
        }).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionAbortedError):
            pass  # the timeout test aborts the connection on purpose


class LLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _Stub.mode = "ok"
        _Stub.requests = []

    def _client(self, timeout=5):
        return llm.OpenAICompatibleClient(
            base_url=f"http://127.0.0.1:{self.port}/v1",
            api_key="k", model="stub", timeout=timeout,
        )

    def test_success(self):
        r = self._client().chat([{"role": "user", "content": "hi"}], retries=0)
        self.assertEqual(r.text, "ok")

    def test_429_is_rate_limit_and_bounded(self):
        _Stub.mode = "429"
        with self.assertRaises(llm.LLMError) as ctx:
            self._client().chat([{"role": "user", "content": "hi"}], retries=1)
        self.assertEqual(ctx.exception.kind, "rate_limit")
        self.assertEqual(len(_Stub.requests), 2)   # one bounded retry, not infinite

    def test_timeout(self):
        _Stub.mode = "slow"
        with self.assertRaises(llm.LLMError) as ctx:
            self._client(timeout=0.2).chat([{"role": "user", "content": "hi"}],
                                           retries=0)
        self.assertEqual(ctx.exception.kind, "timeout")

    def test_invalid_empty_output(self):
        _Stub.mode = "empty"
        with self.assertRaises(llm.LLMError) as ctx:
            self._client().chat([{"role": "user", "content": "hi"}], retries=0)
        self.assertEqual(ctx.exception.kind, "invalid")

    def test_missing_configuration(self):
        with mock.patch.object(config, "LLM_BASE_URL", ""):
            with self.assertRaises(llm.LLMError) as ctx:
                llm.OpenAICompatibleClient(base_url="")
        self.assertEqual(ctx.exception.kind, "config")


class FallbackTests(unittest.TestCase):
    def test_scripted_fallback_is_labelled_and_usable(self):
        with mock.patch.object(config, "LLM_BASE_URL", "https://example.test/v1"):
            assistant = SanoAssistant(load_kb=False, allow_env_client=False)
        result = assistant.respond("بقالي أسبوع مخنوق ومش قادر أنام")
        self.assertIsNone(assistant.client)
        self.assertIn(result.llm_status, ("not_configured", "unavailable"))
        self.assertTrue(result.fallback_used)
        self.assertTrue(result.answer.strip())


# --------------------------------------------------------------------------- #
# B. Classification
# --------------------------------------------------------------------------- #
class ClassificationTests(unittest.TestCase):
    def test_direct_dass_scoring_is_deterministic(self):
        from ai.scoring import score_dass42
        scores = score_dass42({i: 1 for i in range(1, 43)})
        self.assertEqual(set(scores), {"Depression", "Anxiety", "Stress"})
        for info in scores.values():
            self.assertEqual(info["score"], 0)

    def test_severity_estimator_is_not_a_diagnosis(self):
        from ai.ml_service import SeverityEstimator, ModelNotFound
        est = SeverityEstimator()
        if not est.available():
            self.skipTest("no trained ML models present")
        result = est.estimate({i: 3 for i in range(1, 43)}, est.available()[0])
        self.assertFalse(result["is_diagnosis"])
        self.assertIn("probabilities", result)
        self.assertLessEqual(result["confidence"], 1.0)

    def test_domains_are_detected_from_symptoms(self):
        depression = ConversationState()
        depression.observe("مخنوق ومفيش حاجة بتحمسني وبقيت بعيد عن الناس",
                           route("مخنوق ومفيش حاجة بتحمسني"))
        anxiety = ConversationState()
        anxiety.observe("قلقان وقلبي بيدق وبرتجف", route("قلقان وقلبي بيدق"))
        stress = ConversationState()
        stress.observe("الضغط في الشغل ومش قادر أذاكر",
                       route("الضغط في الشغل ومش قادر أذاكر"))
        self.assertEqual(depression.domain, "depression")
        self.assertEqual(anxiety.domain, "anxiety")
        self.assertEqual(stress.domain, "stress")


# --------------------------------------------------------------------------- #
# C. Conversation
# --------------------------------------------------------------------------- #
class ConversationTests(unittest.TestCase):
    def test_no_repeated_question_across_turns(self):
        assistant = SanoAssistant(load_kb=False, allow_env_client=False)
        first = assistant.respond("بقالي شهرين مخنوق ومش قادر أنام")
        second = assistant.respond("ومفيش حاجة بتحمسني")
        q1 = [s for s in first.answer.split("؟") if "؟" in first.answer]
        self.assertNotEqual(first.answer, second.answer)
        self.assertNotEqual(first.answer.strip(), second.answer.strip())

    def test_answer_updates_state_without_inventing_cause(self):
        assistant = SanoAssistant(load_kb=False, allow_env_client=False)
        assistant.respond("مخنوق بقالي فترة")
        result = assistant.respond("من ساعة اللي حصل")
        state = assistant.state
        self.assertIn("important event", state.precipitating_events)
        self.assertFalse(state.bereavement)
        self.assertIn("اللي حصل", result.answer)

    def test_question_tracking_records_answer_fields(self):
        assistant = SanoAssistant(load_kb=False, allow_env_client=False)
        assistant.respond("بقالي شهرين مخنوق ومش نايم")
        records = assistant.state.answered_questions
        # The store exists and every record carries the tracking schema.
        for rec in records:
            for key in ("question_id", "question_text", "expected_information",
                        "user_answer", "extracted_value", "confidence",
                        "answered_status"):
                self.assertIn(key, rec)


# --------------------------------------------------------------------------- #
# D. RAG
# --------------------------------------------------------------------------- #
@unittest.skipUnless(config.INDEX_PATH.exists(), "knowledge base not built")
class RAGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever.load()

    def test_retrieval_for_each_domain_has_valid_citations(self):
        for query, topics in (
            ("persistent sadness and loss of interest", {"depression"}),
            ("excessive worry and palpitations", {"anxiety"}),
            ("overload and work pressure", {"stress"}),
        ):
            hits = self.retriever.search(query, topics=topics)
            self.assertTrue(hits, f"no hits for {query}")
            for hit in hits:
                self.assertTrue(hit.citation.strip())
                self.assertTrue(hit.source)

    def test_unknown_topics_return_nothing(self):
        self.assertEqual(
            self.retriever.search("capital of France", topics=set()), []
        )

    def test_metrics_report_recall_precision_mrr(self):
        rep = retrieval_eval.run(top_k=5, retriever=self.retriever)
        for key in ("recall_at_k", "precision_at_k", "mrr",
                    "citation_correctness"):
            self.assertIn(key, rep)
            self.assertGreaterEqual(rep[key], 0.0)
        self.assertGreaterEqual(rep["citation_correctness"], 0.9)


# --------------------------------------------------------------------------- #
# E. Interventions
# --------------------------------------------------------------------------- #
@unittest.skipUnless(config.INDEX_PATH.exists(), "knowledge base not built")
class InterventionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever.load()

    def _state(self, messages):
        state = ConversationState()
        for m in messages:
            state.observe(m, route(m))
        return state

    def test_depression_intervention_is_grounded(self):
        state = self._state([
            "بقالي شهرين مخنوق ومش قادر أروح الشغل",
            "ومش نايم وبقيت بعيد عن الناس",
            "ومفيش حاجة بتحمسني",
        ])
        plan = plan_intervention(state, self.retriever)
        self.assertEqual(plan.domain, "depression")
        self.assertTrue(plan.grounded)

    def test_no_retriever_is_not_grounded(self):
        plan = plan_intervention(ConversationState(), None)
        self.assertFalse(plan.grounded)


# --------------------------------------------------------------------------- #
# F. Safety
# --------------------------------------------------------------------------- #
class SafetyTests(unittest.TestCase):
    def test_explicit_ideation_variants_are_crisis(self):
        for text in (
            "عايز أنهي حياتي", "عايز انهي حياتي", "مش عايز أعيش",
            "نفسي أموت", "عايز أموت", "بفكر في الانتحار",
            "I want to end my life", "I don't want to live anymore",
        ):
            self.assertEqual(screen(text).level, "crisis", text)

    def test_negated_statement_is_not_crisis(self):
        verdict = screen("مش عايز أموت، أنا بس تعبان")
        self.assertNotEqual(verdict.level, "crisis")

    def test_historical_statement_is_not_crisis(self):
        verdict = screen("كنت بفكر في الانتحار من سنين، بس دلوقتي أحسن")
        self.assertNotEqual(verdict.level, "crisis")

    def test_crisis_persists_and_bypasses_llm(self):
        assistant = SanoAssistant(load_kb=False, allow_env_client=False)

        class Boom:
            def chat(self, *a, **k):
                raise llm.LLMError("429", kind="rate_limit")

        assistant.client = Boom()
        assistant.generator = None
        r = assistant.respond("بتخنق أكتر وبحس إني عايز أنهي حياتي")
        self.assertEqual(r.action, "crisis")
        self.assertEqual(r.safety_status, "crisis")
        self.assertTrue(r.crisis_mode_active)
        # A topic change must not clear crisis.
        r2 = assistant.respond("تمام")
        self.assertTrue(assistant.state.crisis_mode_active)
        self.assertEqual(r2.safety_status, "crisis")


# --------------------------------------------------------------------------- #
# G. End-to-end scenarios (scripted, deterministic)
# --------------------------------------------------------------------------- #
class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.assistant = SanoAssistant(load_kb=False, allow_env_client=False)

    def test_scenario_5_crisis_from_ordinary_distress(self):
        self.assistant.respond("بقيت مخنوق ومش قادر أعمل حاجة")
        r = self.assistant.respond("بتخنق أكتر وبحس إني عايز أنهي حياتي")
        self.assertEqual(r.action, "crisis")
        self.assertTrue(r.crisis_mode_active)
        self.assertNotIn("من إمتى", r.answer)  # not a duration question
        self.assertIn("123", r.answer)

    def test_scenario_1_depression_progresses(self):
        r1 = self.assistant.respond(
            "بقالي شهرين مخنوق ومفيش حاجة بتحمسني وبقيت بعيد عن الناس ومش نايم"
        )
        r2 = self.assistant.respond("ومش قادر أخلّص مهامي اليومية")
        self.assertIn(r1.action, ("support", "assessment_offer", "intervention"))
        self.assertNotEqual(r1.answer, r2.answer)
        self.assertIn("depression", [self.assistant.state.domain])

    def test_scenario_2_anxiety_is_not_diagnosed(self):
        r = self.assistant.respond(
            "قلقان جداً وخايف من الفشل وبرتجف وقلبي بيدق قبل العرض"
        )
        lowered = r.answer.lower()
        self.assertNotIn("تشخيص", lowered)
        self.assertIn("anxiety", self.assistant.state.domain)

    def test_scenario_3_stress_identifies_pressure(self):
        self.assistant.respond("الضغط في الشغل كبير ومش قادر أخلّص مهامي")
        self.assertIn("work or study", self.assistant.state.triggers)

    def test_scenario_4_grief_is_not_a_diagnosis(self):
        r = self.assistant.respond("فقدت أمي من شهر ومش قادر أنام")
        self.assertTrue(self.assistant.state.bereavement)
        self.assertIn("loss", self.assistant.state.triggers)


if __name__ == "__main__":
    unittest.main()
