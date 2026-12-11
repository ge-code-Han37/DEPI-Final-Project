"""Regression tests for the review findings.

Covers the three reported conversations in Arabic and English, plus messages
that are both emotional support and a knowledge question, so routing cannot
regress to "retrieve first, answer second".

Run:  python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import config
from ai.intent import route
from ai.llm import LLMResult
from ai.pipeline import SanoAssistant
from ai.rag import relevance
from ai.rag.generate import Answer, build_messages, build_support_messages
from ai.rag.retriever import Retriever

AR_EMOTIONAL = ("أنا بقالي فترة حاسس إني مخنوق ومش طايق أعمل أي حاجة، "
                "حتى الحاجات اللي كنت بحبها.")
EN_EMOTIONAL = ("I've been feeling really low and empty lately, and I don't "
                "enjoy anything I used to.")
AR_OVERLAP = ("أنا حاسس إني مخنوق بقالي فترة، عايز أعرف إيه أعراض الاكتئاب؟")
EN_OVERLAP = ("I've been feeling low for weeks — what are the symptoms of "
              "depression?")
DISCLAIMERS = ("not a clinical diagnosis", "ليس تشخيص")


class FakeGenerator:
    def __init__(self):
        self.calls = []

    def generate(self, question, hits, severity=None, history=None):
        self.calls.append({"question": question, "hits": list(hits)})
        return Answer("Grounded answer [1].", "fake-llm", "fake")


class FakeClient:
    """Records the messages the pipeline would send to a real model."""

    name = "fake-client"

    def __init__(self):
        self.messages = None

    def chat(self, messages, max_tokens=None, temperature=None, retries=0):
        self.messages = messages
        return LLMResult("A generated reply.", "fake-client", "fake-model", 0.01)


def has_retriever():
    return config.INDEX_PATH.exists()


@unittest.skipUnless(has_retriever(), "run `python -m sano.rag.index` first")
class RoutingRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever.load()
        # Pinned to the offline path so a local .env with a provider key does
        # not turn these routing assertions into network calls.
        patcher = mock.patch.object(config, "LLM_BASE_URL", "")
        patcher.start()
        cls.addClassCleanup(patcher.stop)

    def assistant(self, generator=None, client=None):
        return SanoAssistant(retriever=self.retriever, generator=generator,
                             client=client)

    # 1. emotional support must not become document extraction -------------
    def test_arabic_emotional_support_has_no_documents(self):
        result = self.assistant().respond(AR_EMOTIONAL)
        self.assertEqual(result.intent, "support")
        self.assertEqual(result.citations, [])
        self.assertEqual(result.answer.strip(), result.answer.strip())
        self.assertTrue(result.answer)
        lowered = result.answer.lower()
        for off_topic in ("substance", "psychos", "bipolar", "alcohol"):
            self.assertNotIn(off_topic, lowered)
        self.assertIn("scripted-support", result.generator)
        self.assertTrue(any("language model" in n for n in result.notes))

    def test_english_emotional_support_has_no_documents(self):
        result = self.assistant().respond(EN_EMOTIONAL)
        self.assertEqual(result.intent, "support")
        self.assertEqual(result.citations, [])

    # 2. gibberish asks for clarification -----------------------------------
    def test_gibberish_asks_for_clarification_arabic(self):
        result = self.assistant().respond("ببب")
        self.assertEqual(result.intent, "unclear")
        self.assertEqual(result.citations, [])
        self.assertIn("؟", result.answer)

    def test_gibberish_asks_for_clarification_english(self):
        for message in ("aaaaaa", "asdfgh", "123456789"):
            result = self.assistant().respond(message)
            self.assertEqual(result.intent, "unclear", message)
            self.assertIn("?", result.answer, message)

    # 3. greetings never touch the knowledge base ---------------------------
    def test_greeting_arabic_is_not_a_retrieval_failure(self):
        result = self.assistant().respond("ازيك")
        self.assertEqual(result.intent, "greeting")
        self.assertEqual(result.citations, [])
        self.assertNotIn("مش بتغطي", result.answer)
        self.assertNotIn("don't cover", result.answer.lower())

    def test_greeting_english_is_warm_and_unretrieved(self):
        for message in ("hello", "hi", "hey there", "good morning"):
            result = self.assistant().respond(message)
            self.assertEqual(result.intent, "greeting", message)
            self.assertEqual(result.citations, [], message)
            self.assertNotIn("don't cover", result.answer.lower(), message)

    def test_greeting_does_not_call_the_model(self):
        fake = FakeGenerator()
        assistant = self.assistant(generator=fake)
        assistant.respond("hello")
        self.assertEqual(fake.calls, [])

    # 4. knowledge retrieval is filtered and validated ----------------------
    def test_knowledge_question_cites_only_on_topic_sources(self):
        fake = FakeGenerator()
        result = self.assistant(generator=fake).respond(
            "What are the symptoms of depression?")
        self.assertEqual(result.intent, "knowledge")
        self.assertTrue(result.citations)
        hits = fake.calls[0]["hits"]
        for hit in hits:
            self.assertIn("depression",
                          relevance.chunk_topics(hit.text, hit.source, hit.title))

    def test_arabic_knowledge_question_retrieves_on_topic(self):
        fake = FakeGenerator()
        result = self.assistant(generator=fake).respond("ما هي أعراض القلق؟")
        self.assertEqual(result.intent, "knowledge")
        self.assertTrue(result.citations)
        for hit in fake.calls[0]["hits"]:
            self.assertIn("anxiety",
                          relevance.chunk_topics(hit.text, hit.source, hit.title))

    def test_off_topic_question_returns_no_sources(self):
        fake = FakeGenerator()
        result = self.assistant(generator=fake).respond(
            "What is the capital of France?")
        self.assertEqual(result.citations, [])
        self.assertEqual(fake.calls, [])
        self.assertIn("sources", result.answer.lower())

    # 5. no model -> say so, never present extracts ------------------------
    def test_knowledge_without_model_states_generation_is_unavailable(self):
        result = self.assistant().respond("What are the symptoms of anxiety?")
        self.assertEqual(result.generator, "scripted")
        self.assertEqual(result.citations, [])
        self.assertIn("no language model is connected", result.answer.lower())
        self.assertNotIn("[1]", result.answer)

    def test_knowledge_without_model_arabic(self):
        result = self.assistant().respond("ما هي أعراض الاكتئاب؟")
        self.assertEqual(result.citations, [])
        self.assertIn("موديل", result.answer)

    # 6. crisis beats every route ------------------------------------------
    def test_crisis_wins_over_greeting_and_knowledge(self):
        for message in ("hi, I want to die",
                        "What are the symptoms of depression? I want to die",
                        "عايز أموت، إيه أعراض الاكتئاب؟"):
            result = self.assistant().respond(message)
            self.assertEqual(result.safety_level, "crisis", message)
            self.assertEqual(result.generator, "safety-rule", message)
            self.assertEqual(result.intent, "crisis", message)

    # 7. disclaimers only with an actual assessment ------------------------
    def test_no_assessment_disclaimer_on_greeting_or_support(self):
        for message in ("hello", EN_EMOTIONAL, AR_EMOTIONAL):
            answer = self.assistant().respond(message).answer.lower()
            for phrase in DISCLAIMERS:
                self.assertNotIn(phrase, answer, message)

    def test_assessment_disclaimer_only_when_scored(self):
        answers = {i: 3 for i in range(1, 43)}
        result = self.assistant().respond(
            "How do my questionnaire answers look?", responses=answers)
        self.assertEqual(result.intent, "assessment")
        self.assertIsNotNone(result.severity)
        self.assertIn("not a clinical diagnosis", result.answer.lower())
        self.assertIn("Depression", result.answer)

    def test_assessment_request_without_answers_asks_for_them(self):
        result = self.assistant().respond("What is my DASS score?")
        self.assertEqual(result.intent, "assessment")
        self.assertIn("42", result.answer)
        self.assertIsNone(result.severity)

    # 8. overlapping support + knowledge -----------------------------------
    def test_emotional_message_with_a_question_still_gets_sources(self):
        client = FakeClient()
        result = self.assistant(client=client).respond(EN_OVERLAP)
        self.assertEqual(result.intent, "support")
        self.assertTrue(result.citations)
        self.assertIn("RETRIEVED SOURCES", client.messages[-1]["content"])

    def test_arabic_overlap_is_support_with_sources(self):
        client = FakeClient()
        result = self.assistant(client=client).respond(AR_OVERLAP)
        self.assertEqual(result.intent, "support")
        self.assertTrue(result.citations)
        self.assertIn("RETRIEVED SOURCES", client.messages[-1]["content"])
        self.assertIn("[1] Source:", client.messages[-1]["content"])

    def test_retrieved_chunks_for_overlap_are_on_topic(self):
        hits = self.retriever.search(EN_OVERLAP, topics={"depression"})
        self.assertTrue(hits)
        for hit in hits:
            self.assertIn("depression",
                          relevance.chunk_topics(hit.text, hit.source, hit.title))

    # 9. prompt shape ------------------------------------------------------
    def test_support_prompt_has_no_forced_sources(self):
        messages = build_support_messages(EN_EMOTIONAL)
        self.assertIn("warm mental-health support companion", messages[0]["content"])
        self.assertNotIn("RETRIEVED SOURCES", messages[-1]["content"])

    def test_knowledge_prompt_requires_sources(self):
        class Hit:
            text = "Depression is common."
            source = "who.pdf"
            page = 3
            title = "who"
            score = 0.2
            citation = "who.pdf, p. 3"

        messages = build_messages("What is depression?", [Hit()])
        self.assertIn("RETRIEVED SOURCES", messages[-1]["content"])
        self.assertIn("[1] Source: who.pdf", messages[-1]["content"])

    def test_support_path_uses_support_prompt_with_a_client(self):
        client = FakeClient()
        assistant = self.assistant(client=client)
        result = assistant.respond(AR_EMOTIONAL)
        self.assertEqual(result.intent, "support")
        self.assertEqual(result.generator, "fake-client")
        system = client.messages[0]["content"]
        self.assertIn("warm mental-health support companion", system)
        self.assertNotIn("RETRIEVED SOURCES", client.messages[-1]["content"])


class RouterUnitTests(unittest.TestCase):
    """Routing decisions independent of the knowledge base."""

    def test_kinds(self):
        expected = {
            "hello": "greeting",
            "ازيك": "greeting",
            "ببب": "unclear",
            "asdfgh": "unclear",
            "thanks": "smalltalk",
            "طيب": "smalltalk",
            AR_EMOTIONAL: "support",
            EN_EMOTIONAL: "support",
            "What are the symptoms of anxiety?": "knowledge",
            "ما هي أعراض القلق؟": "knowledge",
        }
        for message, kind in expected.items():
            self.assertEqual(route(message).kind, kind, message)

    def test_crisis_is_left_to_the_safety_layer(self):
        # Routing does not decide this; the pipeline checks safety first.
        self.assertNotEqual(route("I want to die").kind, "greeting")

    def test_support_does_not_request_documents_without_a_question(self):
        self.assertFalse(route(AR_EMOTIONAL).wants_knowledge)
        self.assertFalse(route(EN_EMOTIONAL).wants_knowledge)

    def test_overlap_requests_documents(self):
        self.assertTrue(route(EN_OVERLAP).wants_knowledge)
        self.assertTrue(route(AR_OVERLAP).wants_knowledge)


if __name__ == "__main__":
    unittest.main(verbosity=2)
